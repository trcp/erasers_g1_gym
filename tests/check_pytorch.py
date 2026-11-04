#!/usr/bin/env python3
import torch


def main():
    print("Pytorch version: %s"%torch.__version__)

    if torch.cuda.is_available():
        print("CUDA is available. \nDevice: %s"%torch.cuda.get_device_name(0))
    else:
        print("CUDA is not available.")


if __name__ == "__main__":
    main()
