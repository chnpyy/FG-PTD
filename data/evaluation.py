import os
import pickle
import random
from io import BytesIO

import numpy as np
import torchvision.transforms as transforms
from PIL import Image, ImageFile
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


MEAN = {"imagenet": [0.485, 0.456, 0.406], "clip": [0.48145466, 0.4578275, 0.40821073]}

STD = {"imagenet": [0.229, 0.224, 0.225], "clip": [0.26862954, 0.26130258, 0.27577711]}


def png2jpg(img, quality):
    out = BytesIO()
    img.save(out, format="jpeg", quality=quality)  # ranging from 0-95, 75 is default
    img = Image.open(out)
    # load from memory before ByteIO closes
    img = np.array(img)
    out.close()
    return Image.fromarray(img)


def gaussian_blur(img, sigma):
    img = np.array(img)

    gaussian_filter(img[:, :, 0], output=img[:, :, 0], sigma=sigma)
    gaussian_filter(img[:, :, 1], output=img[:, :, 1], sigma=sigma)
    gaussian_filter(img[:, :, 2], output=img[:, :, 2], sigma=sigma)
    return Image.fromarray(img)


def scale(img, scale_factor):
    width, height = img.size
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)

    resized_img = img.resize((new_width, new_height), Image.LANCZOS)
    return resized_img


def recursively_read(
    rootdir, must_contain, exts=["PNG", "png", "jpg", "JPEG", "jpeg", "bmp"]
):
    out = []

    for r, d, f in os.walk(rootdir):
        for file in f:
            if (file.split(".")[-1] in exts) and (
                must_contain in os.path.join(r, file)
            ):
                out.append(os.path.join(r, file))

    return out


def get_list(path, must_contain=""):
    if ".pickle" in path:
        with open(path, "rb") as f:
            image_list = pickle.load(f)
        image_list = [item for item in image_list if must_contain in item]
    else:
        image_list = recursively_read(path, must_contain)
    return image_list


class RealFakeDataset_for_test(Dataset):
    def __init__(
        self,
        dataset_path,
        max_sample,
        arch,
        jpeg_quality=None,
        gaussian_sigma=None,
        resize_scale=None,
        noise_sigma=None,
    ):
        # assert data_mode in ["wang2020", "ours"]
        self.jpeg_quality = jpeg_quality
        self.gaussian_sigma = gaussian_sigma
        self.resize_scale = resize_scale
        self.noise_sigma = noise_sigma

        real_path, fake_path, data_mode = (
            dataset_path["real_path"],
            dataset_path["fake_path"],
            dataset_path["data_mode"],
        )
        self.is_resize = dataset_path["is_resize"]

        # = = = = = = data path = = = = = = = = = #
        if isinstance(real_path, str) and isinstance(fake_path, str):
            real_list, fake_list = self.read_path(
                real_path, fake_path, data_mode, max_sample
            )
        else:
            real_list = []
            fake_list = []
            for real_p, fake_p in zip(real_path, fake_path):
                real_l, fake_l = self.read_path(real_p, fake_p, data_mode, max_sample)
                real_list += real_l
                fake_list += fake_l

        self.total_list = real_list + fake_list

        # = = = = = =  label = = = = = = = = = #

        self.labels_dict = {}
        for i in real_list:
            self.labels_dict[i] = 0
        for i in fake_list:
            self.labels_dict[i] = 1

        if self.is_resize:
            rz_func = transforms.Resize((256, 256))
        else:
            rz_func = transforms.Compose([])

        stat_from = "imagenet" if arch.lower().startswith("imagenet") else "clip"
        self.transform = transforms.Compose(
            [
                rz_func,
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEAN[stat_from], std=STD[stat_from]),
            ]
        )

    def read_path(self, real_path, fake_path, data_mode, max_sample):
        if data_mode == "wang2020":
            real_list = get_list(real_path, must_contain="0_real")
            fake_list = get_list(fake_path, must_contain="1_fake")
        elif data_mode == "genimage":
            # Explicit class directories: real_path -> nature, fake_path -> ai.
            real_list = get_list(real_path, must_contain="")
            fake_list = get_list(fake_path, must_contain="")

        if max_sample is not None:
            if (max_sample > len(real_list)) or (max_sample > len(fake_list)):
                max_sample = min(len(real_list), len(fake_list))
                print(f"not enough images, max_sample falling to {max_sample}")
            random.shuffle(real_list)
            random.shuffle(fake_list)
            real_list = real_list[0:max_sample]
            fake_list = fake_list[0:max_sample]

        return real_list, fake_list

    def __len__(self):
        return len(self.total_list)

    def __getitem__(self, idx):
        img_path = self.total_list[idx]

        label = self.labels_dict[img_path]
        img = Image.open(img_path).convert("RGB")

        if self.resize_scale is not None:
            img = scale(img, self.resize_scale)

        if self.gaussian_sigma is not None:
            img = gaussian_blur(img, self.gaussian_sigma)
        if self.jpeg_quality is not None:
            img = png2jpg(img, self.jpeg_quality)

        img = self.transform(img)
        return img, label
