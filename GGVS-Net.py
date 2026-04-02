import argparse
import torch
import loader
from torch.utils import data
import model
from PIL import Image
import matplotlib.pyplot as plt

def try_gpu(i=0):
    if torch.cuda.device_count() >= i + 1:
        return torch.device(f'cuda:{i}')
    return torch.device('cpu')

def get_pil_similarity(img1, img2, size=16):
    img1_gray = img1.resize((size, size), Image.Resampling.LANCZOS).convert('L')
    img2_gray = img2.resize((size, size), Image.Resampling.LANCZOS).convert('L')
    pixels1 = list(img1_gray.getdata())
    pixels2 = list(img2_gray.getdata())
    avg1 = sum(pixels1) / len(pixels1)
    avg2 = sum(pixels2) / len(pixels2)
    hash1 = [p >= avg1 for p in pixels1]
    hash2 = [p >= avg2 for p in pixels2]
    matches = sum(1 for i in range(len(hash1)) if hash1[i] == hash2[i])
    return matches / (size * size)

def test(model, gen ,device, data_loader):
    model.eval()
    with torch.no_grad():
        for batch_idx, data in enumerate(data_loader):
            image1 = data['image1'].to(device)
            image2 = data['image2'].to(device)
            label = data['label'].numpy()
            pose1 = data['pose1'].numpy()
            pose2 = data['pose2'].numpy()
            name1 = data['name1'][batch_idx]
            name2 = data['name2'][batch_idx]
            img1 = Image.open('./dataset/10000/Image/' + name1)
            img2 = Image.open('./dataset/10000/Image/' + name2)
            img1 = img1.resize((224, 224))
            img2 = img2.resize((224, 224))

            similar = get_pil_similarity(img1, img2)
            if similar < 0.5 :
                mid,_ = gen(image1, image2)
                image2 = mid

            y_hat = model(image1, image2)
            y_hat = y_hat.cpu().numpy()
            print("Initial Pose:", pose1)
            print("Target Pose:", pose2)
            print("Label move pose:", label)
            print("Pred move pose:", y_hat)

            plt.figure(figsize=(12, 6))
            axs1 = plt.subplot(121)
            axs1.set_title('Initial')
            axs1.imshow(img1)
            axs2 = plt.subplot(122)
            axs2.set_title('Target ')
            axs2.imshow(img2)
            plt.show()

            exit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='test model')
    parser.add_argument('--device', default=0, type=int, help="gpu serial number")
    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--test_folder', default="./dataset/10000", type=str)
    parser.add_argument('--pth_path', default="./checkpoints/regression.pth", type=str)
    parser.add_argument('--genpth_path', default="./checkpoints/gen.pth", type=str)

    args = parser.parse_args()

    DEVICE = try_gpu(args.device)
    BATCH_SIZE = args.batch_size
    PTH_PATH = args.pth_path
    GENPTH_PATH = args.genpth_path
    TEST_FOLDER = args.test_folder

    MODEL = model.Regression(pretrained=False).to(DEVICE)
    MODEL.load_state_dict(torch.load(PTH_PATH))
    GEN = model.TNet_Visual().to(DEVICE)
    MODEL.load_state_dict(torch.load(GENPTH_PATH))

    dataset = loader.LoadVSTestDataset(data_root=TEST_FOLDER)
    data_loader = data.DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    test(MODEL, GEN, DEVICE, data_loader)


