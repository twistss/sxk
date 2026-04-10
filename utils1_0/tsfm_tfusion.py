import numpy as np
import torch
from scipy.ndimage import rotate

class RandomRotate:
    def __init__(self, random_state, angle_spectrum=10, axes=None, mode='reflect', order=0, **kwargs):
        if axes is None:
            axes = [(1, 0), (2, 1), (2, 0)]
        else:
            assert isinstance(axes, list) and len(axes) > 0
        self.random_state = random_state
        self.angle_spectrum = angle_spectrum
        self.axes = axes
        self.mode = mode
        self.order = order

    def __call__(self, volumes, label, type):
        axis = self.axes[self.random_state.randint(len(self.axes))]
        angle = self.random_state.randint(-self.angle_spectrum, self.angle_spectrum)
        for i in range(len(volumes)+1):
            m = volumes[i] if i != len(volumes) else label
            if m.ndim == 3:
                m = rotate(m, angle, axes=axis, reshape=False, order=self.order, mode=self.mode, cval=-1)
            else:
                channels = [rotate(m[c], angle, axes=axis, reshape=False, order=self.order, mode=self.mode, cval=-1) for c
                            in range(m.shape[0])]
                m = np.stack(channels, axis=0)
            if i != len(volumes):
                volumes[i] = m
            else:
                label = m
        return volumes, label, None

class RandomFlip:
    def __init__(self, random_state, axis_prob=0.5, **kwargs):
        assert random_state is not None, 'RandomState cannot be None'
        self.random_state = random_state
        self.axes = (0, 1, 2)
        self.axis_prob = axis_prob

    def __call__(self, volumes, label, type):

        assert label.ndim in [3, 4], 'Supports only 3D (DxHxW) or 4D (CxDxHxW) images'
        for axis in self.axes:
            if self.random_state.uniform() > self.axis_prob:
                for i in range(len(volumes) + 1):
                    m = volumes[i] if i != len(volumes) else label
                    if m.ndim == 3:
                        m = np.flip(m, axis)
                    else:
                        channels = [np.flip(m[c], axis) for c in range(m.shape[0])]
                        m = np.stack(channels, axis=0)
                    if i != len(volumes):
                        volumes[i] = m
                    else:
                        label = m
        return volumes, label, None

class ThrowFirstZ:
    def __init__(self):
        self.p = None

    def __call__(self, volumes, label, type):
        volumes[0] = volumes[0][3:,:,:]
        volumes[1] = volumes[1][3:,:,:]
        volumes[2] = volumes[2][3:,:,:]
        volumes[3] = volumes[3][3:,:,:]
        label = label[3:,:,:]
        return volumes, label, None


class RandomCrop:
    def __init__(self, size, **kwargs):
        self.size = size
        self.background = 0
        self.upper_bound1 = 152
        self.upper_bound2 = 240

    def __call__(self, volumes, label, type):
        data_t1ce = volumes[0]
        data_t1 = volumes[1]
        data_t2 = volumes[2]
        data_flair = volumes[3]

        brain_mask = (data_t1ce != data_t1ce[0, 0, 0]) & (data_t1 != data_t1[0, 0, 0]) & (data_t2 != data_t2[0, 0, 0]) \
                     & (data_flair != data_flair[0, 0, 0])

        brain = np.where(brain_mask != self.background)
        min_z = int(np.min(brain[0]))
        max_z = int(np.max(brain[0])) + 1
        min_y = int(np.min(brain[1]))
        max_y = int(np.max(brain[1])) + 1
        min_x = int(np.min(brain[2]))
        max_x = int(np.max(brain[2])) + 1

        min_z, max_z = random_crop(min_z, max_z, self.size, self.upper_bound1, type)
        min_y, max_y = random_crop(min_y, max_y, self.size, self.upper_bound2, type)
        min_x, max_x = random_crop(min_x, max_x, self.size, self.upper_bound2, type)
        resizer = (slice(min_z, max_z), slice(min_y, max_y), slice(min_x, max_x))

        volumes[0] = data_t1ce[resizer]
        volumes[1] = data_t1[resizer]
        volumes[2] = data_t2[resizer]
        volumes[3] = data_flair[resizer]
        label = label[resizer]
        # 保持标签原始类别，不做二值化/通道转换
        return volumes, label, [min_z, max_z, min_y, max_y, min_x, max_x]

def random_crop(min, max, size, upper_bound, type):
    gap = (max - min)
    if size == gap:
        return min, max
    if gap > size:
        i = (gap-size)//2 if type in ['test', 'val'] else torch.randint(0, gap-size, (1,))[0]
        min = min + i
        max = min + size
    else:
        i = (size-gap)//2 if type in ['test', 'val'] else torch.randint(0, size-gap, (1,))[0]
        if min - i < 0:
            min = 0
            max = min + size
        elif min - i + size >= upper_bound:
            max = upper_bound - 1
            min = max - size
        else:
            min = min - i
            max = min + size
    return min, max

class ToLongTensor:
    def __init__(self):
        self.type = None
    def __call__(self, lbl):

        return torch.from_numpy(lbl).long()


class NpToTensor:
    def __init__(self):
        self.type = None
    def __call__(self, v):
        return torch.tensor(v)


class Standardize:

    def __init__(self):
        self.eps = 1e-10

    def __call__(self, m):
        mean = np.mean(m)
        std = np.std(m)
        return (m - mean) / np.clip(std, a_min=self.eps, a_max=None)

class Normalize:

    def __init__(self):
        self.eps = 1e-10
    def __call__(self, v):
        max_value = np.max(v)
        min_value = np.min(v)
        value_range = max_value - min_value
        norm_0_1 = (v - min_value) / value_range
        return np.clip(2 * norm_0_1 - 1, -1, 1)

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, volumes, label, type):
        crop_size = None
        for t in self.transforms:
            volumes, label, crop_size = t(volumes, label, type)
        return volumes, label, crop_size

def __call__(self, volumes, label, type):
    # 修改断言，确保可以接受单通道标签
    if label.ndim not in [3, 4]:
        print(f"[警告] 标签维度不符合要求: {label.ndim}, shape: {label.shape}")
        # 尝试调整维度
        if label.ndim > 4:
            print(f"[调整] 标签从 {label.shape} 取第一个通道")
            label = label[0]  # 取第一个通道
    
    # 确保标签是3D格式的 (DxHxW)
    if label.ndim != 3:
        print(f"[警告] 标签维度不是3D，当前维度: {label.ndim}, shape: {label.shape}")
        
        # 如果是4D标签 (CxDxHxW)，取第一个通道
        if label.ndim == 4:
            label = label[0]  # 取第一个通道
        
        # 如果是其他维度，尝试调整为3D
        else:
            try:
                # 尝试reshape为3D
                original_shape = label.shape
                label = label.reshape(original_shape[-3:])
                print(f"[变换] 标签从 {original_shape} 调整为 {label.shape}")
            except Exception as e:
                print(f"[错误] 无法调整标签维度: {e}")
                # 创建空标签
                label = np.zeros_like(volumes[0])
    
    # 保持标签原始类别，不做二值化/通道转换
    crop_size = None  # 定义 crop_size，或根据你的逻辑设置实际值
    return volumes, label, crop_size

# 修改RandomCrop3D类的__call__方法
class RandomCrop3D(object):
    # ...existing code...
    
    def __call__(self, volumes, label, type):
        # 处理标签维度
        original_label_shape = label.shape
        original_label_ndim = label.ndim
        
        # 如果是4D标签 (CxDxHxW)，需要特别处理
        if original_label_ndim == 4:
            # 取第一个通道进行裁剪操作
            label_3d = label[0]
        else:
            label_3d = label
            
        # ...existing code for cropping...

        # 假设 volumes[0] 是裁剪后的体积，获取裁剪区域的坐标
        # 这里假设 volumes[0] 的 shape 是 (z_max-z_min, y_max-y_min, x_max-x_min)
        # 你需要根据你的实际裁剪逻辑获取这些坐标
        # 例如，如果你有 crop_size 或者 min/max 坐标，可以这样：
        # 这里以 RandomCrop 类的返回为例
        crop_info = None
        if hasattr(self, 'crop_info'):
            crop_info = self.crop_info
        elif 'crop_size' in locals():
            crop_size = None  # Ensure crop_size is defined
            crop_info = crop_size
        # 如果 crop_info 可用，则解包
        if crop_info is not None and len(crop_info) == 6:
            z_min, z_max, y_min, y_max, x_min, x_max = crop_info
        else:
            # 如果没有 crop_info，则默认从0开始，使用裁剪后体积的大小
            z_min, y_min, x_min = 0, 0, 0
            z_max, y_max, x_max = volumes[0].shape[0], volumes[0].shape[1], volumes[0].shape[2]

        # 如果原始标签是4D，需要还原维度
        if original_label_ndim == 4:
            cropped_label_4d = np.zeros((original_label_shape[0], z_max-z_min, y_max-y_min, x_max-x_min), dtype=label.dtype)
            for c in range(original_label_shape[0]):
                channel_label = label[c]
                cropped_channel = channel_label[z_min:z_max, y_min:y_max, x_min:x_max]
                cropped_label_4d[c] = cropped_channel
            cropped_label = cropped_label_4d
        else:
            cropped_label = label[z_min:z_max, y_min:y_max, x_min:x_max]
        return volumes, cropped_label, crop_size

# 修改RandomCrop3D类的__call__方法
class RandomCrop3D(object):
    # ...existing code...
    
    def __call__(self, volumes, label, type):
        # 处理标签维度
        original_label_shape = label.shape
        original_label_ndim = label.ndim
        
        # 如果是4D标签 (CxDxHxW)，需要特别处理
        if original_label_ndim == 4:
            # 取第一个通道进行裁剪操作
            label_3d = label[0]
        else:
            label_3d = label
            
        # ...existing code for cropping...

        # 假设 volumes[0] 是裁剪后的体积，获取裁剪区域的坐标
        # 这里假设 volumes[0] 的 shape 是 (z_max-z_min, y_max-y_min, x_max-x_min)
        # 你需要根据你的实际裁剪逻辑获取这些坐标
        # 例如，如果你有 crop_size 或者 min/max 坐标，可以这样：
        # 这里以 RandomCrop 类的返回为例
        crop_info = None
        if hasattr(self, 'crop_info'):
            crop_info = self.crop_info
        elif 'crop_size' in locals():
            crop_size = None  # Ensure crop_size is defined
            crop_info = crop_size
        # 如果 crop_info 可用，则解包
        if crop_info is not None and len(crop_info) == 6:
            z_min, z_max, y_min, y_max, x_min, x_max = crop_info
        else:
            # 如果没有 crop_info，则默认从0开始，使用裁剪后体积的大小
            z_min, y_min, x_min = 0, 0, 0
            z_max, y_max, x_max = volumes[0].shape[0], volumes[0].shape[1], volumes[0].shape[2]

        # 如果原始标签是4D，需要还原维度
        if original_label_ndim == 4:
            # 创建空的裁剪后的4D标签
            cropped_label_4d = np.zeros((original_label_shape[0], z_max-z_min, y_max-y_min, x_max-x_min), 
                                        dtype=label.dtype)

            # 对每个通道进行相同的裁剪
            for c in range(original_label_shape[0]):
                # 获取通道c的标签
                channel_label = label[c]

                # 进行裁剪
                cropped_channel = channel_label[z_min:z_max, y_min:y_max, x_min:x_max]

                # 保存裁剪后的通道
                cropped_label_4d[c] = cropped_channel

            # 使用4D标签替换3D标签
            cropped_label = cropped_label_4d
            
        return volumes, cropped_label, crop_size

# ...existing code...

