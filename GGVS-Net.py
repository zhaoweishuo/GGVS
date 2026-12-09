import argparse

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import normalize, to_pil_image

from loader.vsloader import RGB_MEAN, RGB_STD, LoadVSTestDataset
from model.MiddleGen import TNet_Visual
from model.RegressionNet import Regression


SWITCH_THRESHOLD = 0.6


def try_gpu(index=0):
    if 0 <= index < torch.cuda.device_count():
        return torch.device(f"cuda:{index}")
    return torch.device("cpu")


def get_pil_similarity(img1, img2, size=16):
    def average_hash(image):
        gray = image.convert("L").resize(
            (size, size), Image.Resampling.LANCZOS
        )
        pixels = np.asarray(gray)
        return pixels >= pixels.mean()

    return float(np.mean(average_hash(img1) == average_hash(img2)))


def select_reference(gen, current, desired, desired_reg, similarity, locked):
    if locked or similarity >= SWITCH_THRESHOLD:
        return desired_reg, True

    middle, _ = gen(current, desired)
    return normalize(middle, RGB_MEAN, RGB_STD), False


@torch.inference_mode()
def test(regressor, generator, device, data_loader, gen_input, max_samples, show):
    regressor.eval()
    generator.eval()
    processed = 0

    for batch in data_loader:
        for i in range(len(batch["name1"])):
            current_img = to_pil_image(batch["image1_raw"][i])
            desired_img = to_pil_image(batch["image2_raw"][i])
            current_reg = batch["image1"][i:i + 1].to(device)
            desired_reg = batch["image2"][i:i + 1].to(device)

            if gen_input == "unit":
                current_gen = batch["image1_raw"][i:i + 1].to(device)
                desired_gen = batch["image2_raw"][i:i + 1].to(device)
            else:
                current_gen = current_reg
                desired_gen = desired_reg

            similarity = get_pil_similarity(current_img, desired_img)
            reference, locked = select_reference(
                generator, current_gen, desired_gen, desired_reg, similarity, False
            )
            prediction = regressor(current_reg, reference)[0].cpu().tolist()

            print("Current image:", batch["name1"][i])
            print("Desired image:", batch["name2"][i])
            print("Average-hash similarity:", similarity)
            print("Regression reference:", "desired" if locked else "intermediate")
            print("Predicted relative pose to reference:", prediction)
            if locked:
                print("Ground-truth relative pose to desired:", batch["label"][i].tolist())

            if show:
                import matplotlib.pyplot as plt

                _, axes = plt.subplots(1, 2, figsize=(12, 6))
                axes[0].imshow(current_img)
                axes[0].set_title("Current")
                axes[1].imshow(desired_img)
                axes[1].set_title("Desired")
                plt.show()

            processed += 1
            if processed >= max_samples:
                return


def main():
    parser = argparse.ArgumentParser(description="Run GGVS image-pair inference")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=1)
    parser.add_argument("--test_folder", default="./dataset/10000")
    parser.add_argument("--pairs_csv")
    parser.add_argument("--pth_path", default="./checkpoints/regression.pth")
    parser.add_argument("--genpth_path", default="./checkpoints/gen.pth")
    parser.add_argument("--pose_format", choices=("rotvec", "euler"), required=True)
    parser.add_argument("--euler_order")
    parser.add_argument("--degrees", action="store_true")
    parser.add_argument("--translation_scale", type=float, default=1.0)
    parser.add_argument("--world_to_pose", action="store_true")
    parser.add_argument("--hand_eye_path")
    parser.add_argument("--gen_input", choices=("unit", "imagenet"), default="imagenet")
    slot_init = parser.add_mutually_exclusive_group()
    slot_init.add_argument("--slot_seed", type=int, default=0)
    slot_init.add_argument("--slot_noise_path")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.pose_format == "euler" and not args.euler_order:
        parser.error("--pose_format euler requires --euler_order")
    if args.batch_size < 1 or args.max_samples < 1:
        parser.error("--batch_size and --max_samples must be positive")

    hand_eye = None
    if args.hand_eye_path:
        hand_eye = np.load(args.hand_eye_path, allow_pickle=False)

    dataset = LoadVSTestDataset(
        args.test_folder,
        args.pose_format,
        pairs_csv=args.pairs_csv,
        euler_order=args.euler_order,
        degrees=args.degrees,
        translation_scale=args.translation_scale,
        world_to_pose=args.world_to_pose,
        hand_eye=hand_eye,
    )
    device = try_gpu(args.device)
    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda"
    )

    regressor = Regression(pretrained=False)
    generator = TNet_Visual(eval_slot_seed=args.slot_seed)
    regressor.load_state_dict(torch.load(args.pth_path, map_location="cpu", weights_only=True))
    generator.load_state_dict(torch.load(args.genpth_path, map_location="cpu", weights_only=True))

    if args.slot_noise_path:
        generator.slot_attn.set_eval_noise(np.load(args.slot_noise_path, allow_pickle=False))

    regressor.to(device)
    generator.to(device)
    test(regressor, generator, device, data_loader, args.gen_input, args.max_samples, args.show)


if __name__ == "__main__":
    main()