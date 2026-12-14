import argparse
import os

import torch

from training import util


class BaseOptions:
    def __init__(self):
        self.initialized = False

    def initialize(self, parser):
        parser.add_argument("--mode", default="binary")
        parser.add_argument(
            "--arch", type=str, default="CLIP:ViT-L/14", choices=["CLIP:ViT-L/14"]
        )
        parser.add_argument("--fix_backbone", action="store_true")

        # data augmentation
        parser.add_argument("--rz_interp", default="bilinear")
        parser.add_argument("--blur_prob", type=float, default=0)
        parser.add_argument("--blur_sig", default="0.0,2.0")
        parser.add_argument("--jpg_prob", type=float, default=0)
        parser.add_argument("--jpg_method", default="cv2,pil")
        parser.add_argument("--jpg_qual", default="70,100")

        parser.add_argument(
            "--real_list_path",
            default=None,
            help="only used if data_mode==ours: path for the list of real images, which should contain train.pickle and val.pickle",
        )
        parser.add_argument(
            "--fake_list_path",
            default=None,
            help="only used if data_mode==ours: path for the list of fake images, which should contain train.pickle and val.pickle",
        )
        parser.add_argument(
            "--wang2020_data_path",
            default="datasets/ufd",
            help="only used if data_mode==wang2020 it should contain train and test folders",
        )
        parser.add_argument("--data_mode", default="wang2020", help="wang2020 or ours")
        parser.add_argument(
            "--data_label",
            default="train",
            help="label to decide whether train or validation dataset",
        )
        parser.add_argument(
            "--weight_decay", type=float, default=0.0, help="loss weight for l2 reg"
        )

        parser.add_argument("--class_bal", action="store_true")
        parser.add_argument(
            "--batch_size", type=int, default=256, help="input batch size"
        )
        parser.add_argument(
            "--loadSize", type=int, default=256, help="scale images to this size"
        )
        parser.add_argument(
            "--cropSize", type=int, default=224, help="then crop to this size"
        )

        parser.add_argument(
            "--select_k",
            type=int,
            default=5,
            help="number of consecutive encoder layers",
        )

        # FG-PTD: patch-level transition and frequency guidance
        parser.add_argument(
            "--use_patch_transition",
            action="store_true",
            help="enable patch-level inter-layer transition branch",
        )
        parser.add_argument(
            "--use_freq_guidance",
            action="store_true",
            help="enable frequency-guided residual gating on patch transitions (original version)",
        )
        parser.add_argument(
            "--use_cross_layer_freq",
            action="store_true",
            help="enable cross-layer frequency transition branch (enhanced dual-domain version)",
        )
        parser.add_argument(
            "--freq_mode",
            type=str,
            default="dwt_fft",
            choices=["none", "dwt", "fft_phase", "dwt_fft"],
            help="frequency sources for guidance",
        )
        parser.add_argument(
            "--patch_pool",
            type=str,
            default="mean",
            choices=["mean", "topk"],
            help="patch aggregation strategy",
        )
        parser.add_argument(
            "--topk_patch",
            type=int,
            default=64,
            help="number of patches kept by top-k pooling",
        )
        parser.add_argument(
            "--fusion_mode",
            type=str,
            default="gated",
            choices=["concat", "gated", "dual_domain"],
            help="how patch/freq branches are fused",
        )
        parser.add_argument(
            "--freq_alpha",
            type=float,
            default=0.5,
            help="initial learnable residual-gating strength",
        )
        parser.add_argument(
            "--detach_clip_features",
            action="store_true",
            help="detach CLIP intermediate features before patch branch",
        )
        parser.add_argument(
            "--freq_proj_dim",
            type=int,
            default=256,
            help="projection dimension for cross-layer frequency transition",
        )
        parser.add_argument(
            "--use_freq_select",
            action="store_true",
            help="enable frequency-modulated layer selection (replaces multiplicative gating)",
        )
        parser.add_argument(
            "--freq_context_dim",
            type=int,
            default=128,
            help="dimension of the frequency context vector for layer selection",
        )

        parser.add_argument(
            "--gpu_ids",
            type=str,
            default="0",
            help="gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU",
        )
        parser.add_argument(
            "--name",
            type=str,
            default="experiment_name",
            help="name of the experiment. It decides where to store samples and models",
        )
        parser.add_argument(
            "--num_threads", default=4, type=int, help="# threads for loading data"
        )
        parser.add_argument(
            "--checkpoints_dir",
            type=str,
            default="checkpoints",
            help="models are saved here",
        )
        parser.add_argument(
            "--serial_batches",
            action="store_true",
            help="if true, takes images in order to make batches, otherwise takes them randomly",
        )
        parser.add_argument(
            "--resize_or_crop",
            type=str,
            default="scale_and_crop",
            help="scaling and cropping of images at load time [resize_and_crop|crop|scale_width|scale_width_and_crop|none]",
        )
        parser.add_argument(
            "--no_flip",
            action="store_true",
            help="if specified, do not flip the images for data augmentation",
        )
        parser.add_argument(
            "--init_type",
            type=str,
            default="normal",
            help="network initialization [normal|xavier|kaiming|orthogonal]",
        )
        parser.add_argument(
            "--init_gain",
            type=float,
            default=0.02,
            help="scaling factor for normal, xavier and orthogonal.",
        )
        parser.add_argument(
            "--suffix",
            default="",
            type=str,
            help="customized suffix: opt.name = opt.name + suffix: e.g., {model}_{netG}_size{loadSize}",
        )
        self.initialized = True
        return parser

    def gather_options(self):
        # initialize parser with basic options
        if not self.initialized:
            parser = argparse.ArgumentParser(
                formatter_class=argparse.ArgumentDefaultsHelpFormatter
            )
            parser = self.initialize(parser)

        # get the basic options
        opt, _ = parser.parse_known_args()
        self.parser = parser

        return parser.parse_args()

    def print_options(self, opt):
        message = ""
        message += "----------------- Options ---------------\n"
        for k, v in sorted(vars(opt).items()):
            comment = ""
            default = self.parser.get_default(k)
            if v != default:
                comment = "\t[default: %s]" % str(default)
            message += "{:>25}: {:<30}{}\n".format(str(k), str(v), comment)
        message += "----------------- End -------------------"
        print(message)

        # save to the disk
        expr_dir = os.path.join(opt.checkpoints_dir, opt.name)
        util.mkdirs(expr_dir)
        file_name = os.path.join(expr_dir, "opt.txt")
        with open(file_name, "wt") as opt_file:
            opt_file.write(message)
            opt_file.write("\n")

    def parse(self, print_options=True):
        opt = self.gather_options()
        opt.isTrain = self.isTrain  # train or test

        # process opt.suffix
        if opt.suffix:
            suffix = ("_" + opt.suffix.format(**vars(opt))) if opt.suffix != "" else ""
            opt.name = opt.name + suffix

        if print_options:
            self.print_options(opt)

        # set gpu ids
        str_ids = opt.gpu_ids.split(",")
        opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                opt.gpu_ids.append(id)
        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(opt.gpu_ids[0])

        # additional
        # opt.classes = opt.classes.split(',')
        opt.rz_interp = opt.rz_interp.split(",")
        opt.blur_sig = [float(s) for s in opt.blur_sig.split(",")]
        opt.jpg_method = opt.jpg_method.split(",")
        opt.jpg_qual = [int(s) for s in opt.jpg_qual.split(",")]
        if len(opt.jpg_qual) == 2:
            opt.jpg_qual = list(range(opt.jpg_qual[0], opt.jpg_qual[1] + 1))
        elif len(opt.jpg_qual) > 2:
            raise ValueError("Shouldn't have more than 2 values for --jpg_qual.")

        self.opt = opt
        return self.opt
