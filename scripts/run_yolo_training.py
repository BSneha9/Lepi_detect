"""
Running YOLOv7 model tariing on custom dataset. 

Examples:
Run:   python run_yolo_training.py /home/object_detect/yolo_copy --batch-size 16 --data data/custom.yaml --cfg cfg/training/yolov7_custom.yaml 

"""
## Load modules
import argparse
import glob
import os
import subprocess

# Read options from the command line
parser = argparse.ArgumentParser()
parser.add_argument("DIR", help="Working dir path")
parser.add_argument("--batch-size", default="16", help="images per batch")
parser.add_argument("--data", default="data/coco.yaml", help="path to dataset configuration file")
parser.add_argument("--cfg", default="cfg/training/yolov7.yaml", help="path to model architecture configuration file")
parser.add_argument("--name", default="yolov7x_try1", help="name of this run")
parser.add_argument("--device", default="cpu", help="cpu, or GPU number like 0")
parser.add_argument("--weights", default="yolov7.pt", help="pretrained weights file")

args = parser.parse_args()


working_DIR = args.DIR
os.chdir(working_DIR)

train_impath = os.path.abspath("custom_dataset/images/train") + "/"
val_impath = os.path.abspath("custom_dataset/images/val") + "/"
train_file = "custom_dataset/train.txt"
val_file = "custom_dataset/val.txt"

# Make train.txt and val.txt (lists of image paths)
with open(train_file, 'w') as file:
    for image_path in glob.glob(train_impath + '*.jpg'):
        # print(image_path)
        file.write("{}\n".format(image_path))

with open(val_file, 'w') as file:
    for image_path in glob.glob(val_impath + '*.jpg'):
        # print(image_path)
        file.write("{}\n".format(image_path))


# Start training
print("Starting training...")

subprocess.run([
    "python", "train.py",
    "--workers", "4",
    "--device", args.device,
    "--batch-size", args.batch_size,
    "--data", args.data,
    "--img", "640", "640",
    "--cfg", args.cfg,
    "--weights", args.weights,
    "--name", args.name,
    "--hyp", "data/hyp.scratch.p5.yaml",
], check=True)


print("Done!")
