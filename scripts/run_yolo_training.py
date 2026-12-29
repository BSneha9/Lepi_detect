"""
Running YOLOv7 model tariing on custom dataset. 

Examples:
Run:   python train_yolov7_custom.py
Or:    python train_yolov7_custom.py --device 0 --batch-size 8

"""
## Load modules
import glob
import os
import subprocess

# 1. Read options from the command line
parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cpu", help="cpu, or GPU number like 0")
parser.add_argument("--batch-size", default="16", help="images per batch")
parser.add_argument("--name", default="yolov7x_try1", help="name of this run")
parser.add_argument("--name", default="yolov7.yaml", help="name of this run")
--data
args = parser.parse_args("--cfg", default="")


os.chdir('/home/sbhansali/object_detect/yolo_copy/custom_dataset')

train_impath = "/custom_dataset/images/train/"
val_impath = "/custom_dataset/images/val/"
train_file = 'train.txt'
val_file = 'val.txt'

with open(train_file, 'w') as file:
    for image_path in glob.glob(train_impath + '*.jpg'):
        # print(image_path)
        file.write("{}\n".format(image_path))

with open(val_file, 'w') as file:
    for image_path in glob.glob(val_impath + '*.jpg'):
        # print(image_path)
        file.write("{}\n".format(image_path))

        

os.chdir('/home/sbhansali/object_detect/yolo_copy')

print("\n")
print("GOING TO START DETECTING...")
print("\n")


subprocess.run(['python', 'train.py', '--workers', '4', '--device', 'cpu', '--batch-size', '16', '--data', 'data/custom.yaml', '--img', '640', '640', '--cfg', 'cfg/training/yolov7_custom.yaml', '--weights', '', '--name', 'yolov7x_try1', '--hyp', 'data/hyp.scratch.p5.yaml'])

print("\n")
print("\n")
print("done")
