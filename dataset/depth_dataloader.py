import os
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms
import random
import numpy as np
from PIL import ImageEnhance
import torch
import cv2
from .joint_transforms import Resize, RandomHorizontallyFlip, Compose

# several data augumentation strategies
def cv_random_flip(img, label, depth, edge):
    # left right flip
    flip_flag = random.randint(0, 1)
    if flip_flag == 1:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
        depth = depth.transpose(Image.FLIP_LEFT_RIGHT)
        if edge is not None:
            edge = edge.transpose(Image.FLIP_LEFT_RIGHT)
    return img, label, depth, edge


def randomCrop(image, label, depth, edge):
    border = 30
    image_width = image.size[0]
    image_height = image.size[1]
    crop_win_width = np.random.randint(image_width - border, image_width)
    crop_win_height = np.random.randint(image_height - border, image_height)
    random_region = (
        (image_width - crop_win_width) >> 1, (image_height - crop_win_height) >> 1, (image_width + crop_win_width) >> 1,
        (image_height + crop_win_height) >> 1)
    if edge is not None:
        return image.crop(random_region), label.crop(random_region), depth.crop(random_region), edge.crop(random_region)
    return image.crop(random_region), label.crop(random_region), depth.crop(random_region), edge


def randomRotation(image, label, depth, edge):
    mode = Image.BICUBIC
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        image = image.rotate(random_angle, mode)
        label = label.rotate(random_angle, mode)
        depth = depth.rotate(random_angle, mode)
        if edge is not None:
            edge = edge.rotate(random_angle, mode)
    return image, label, depth, edge


def colorEnhance(image):
    bright_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Brightness(image).enhance(bright_intensity)
    contrast_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Contrast(image).enhance(contrast_intensity)
    color_intensity = random.randint(0, 20) / 10.0
    image = ImageEnhance.Color(image).enhance(color_intensity)
    sharp_intensity = random.randint(0, 30) / 10.0
    image = ImageEnhance.Sharpness(image).enhance(sharp_intensity)
    return image


def randomGaussian(image, mean=0.1, sigma=0.35):
    def gaussianNoisy(im, mean=mean, sigma=sigma):
        for _i in range(len(im)):
            im[_i] += random.gauss(mean, sigma)
        return im

    img = np.asarray(image)
    width, height = img.shape
    img = gaussianNoisy(img[:].flatten(), mean, sigma)
    img = img.reshape([width, height])
    return Image.fromarray(np.uint8(img))


def randomPeper(img):
    img = np.array(img)
    noiseNum = int(0.0015 * img.shape[0] * img.shape[1])
    for i in range(noiseNum):

        randX = random.randint(0, img.shape[0] - 1)

        randY = random.randint(0, img.shape[1] - 1)

        if random.randint(0, 1) == 0:

            img[randX, randY] = 0

        else:

            img[randX, randY] = 255
    return Image.fromarray(img)

def make_dataset(root):
    image_path = os.path.join(root,'Imgs')
    depth_path = os.path.join(root,'DepthV3')
    gt_path = os.path.join(root,'GT')

    #分割对应路径下的文件名和后缀
    img_list = [os.path.splitext(f)[0] for f in os.listdir(image_path) if f.endswith('.jpg')]  
    
    #返回列表，每个元素是元组，（图片，mask图）
    # return [(os.path.join(image_path,img_name +'.jpg'),os.path.join(depth_path,img_name+'.jpg'),os.path.join(gt_path,img_name+'.png')) for img_name in img_list]
    return [(os.path.join(image_path,img_name +'.jpg'),os.path.join(depth_path,img_name+'.jpg'),os.path.join(gt_path,img_name+'.png')) for img_name in img_list]  

class ImageFolder(data.Dataset):

    def __init__(self, root, train_size):
        self.root = root
        joint_transform = Compose([
            RandomHorizontallyFlip(),                      
            Resize((train_size, train_size))         
        ])

        img_transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),          
            transforms.ToTensor(),                                                                  
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])                     
        ])

        gt_transform = transforms.ToTensor()                      

        dp_transform = transforms.ToTensor()  
        self.imges = make_dataset(root)
        self.joint_transform = joint_transform
        self.transform = img_transform
        self.gt_transform = gt_transform
        self.dp_transform = dp_transform

    
    def __getitem__(self, index):
        img_path,dep_path,gt_path = self.imges[index]
        img = Image.open(img_path).convert('RGB')
        dp = Image.open(dep_path).convert('RGB')
        gt = Image.open(gt_path).convert('L')
        if self.joint_transform is not None:
            img,gt,dp = self.joint_transform(img,gt,dp)
        if self.transform is not None:
            img = self.transform(img)
        if self.gt_transform is not None:
            gt = self.gt_transform(gt)
        if self.dp_transform is not None:
            dp = self.dp_transform(dp)
            # dp = 1 - dp

        return img , gt ,dp

    def __len__(self):
        return len(self.imges)

# dataset for training
class DepthRGBDataset(data.Dataset):
    def __init__(self, image_root, gt_root, depth_root, edge_root, trainsize):
        self.trainsize = trainsize
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.edge_root = edge_root
        if edge_root is not None:  
            self.edges = [edge_root + f for f in os.listdir(edge_root) if f.endswith('.jpg') or f.endswith('.png')]
            self.edges = sorted(self.edges)
            self.edge_transform = transforms.Compose([
                transforms.Resize((self.trainsize, self.trainsize)),
                transforms.ToTensor()])
        self.depths = [depth_root + f for f in os.listdir(depth_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.depths = sorted(self.depths)
        self.filter_files()
        self.img_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])

        self.depth_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor()])

        self.size = len(self.images)

    def __getitem__(self, index):
        if self.edge_root is not None:
            edge = self.binary_loader(self.edges[index])
        else:
            edge = None
        image = self.rgb_loader(self.images[index])
        gt = self.binary_loader(self.gts[index])
        depth = self.depth_loader(self.depths[index]) 

        image, gt, depth, edge = cv_random_flip(image, gt, depth, edge)
        image, gt, depth, edge = randomCrop(image, gt, depth, edge)
        image, gt, depth, edge = randomRotation(image, gt, depth, edge)

        image = colorEnhance(image)
        gt = randomPeper(gt)
        depth = randomPeper(depth)

        image = self.img_transform(image)
        gt = self.gt_transform(gt)
        depth = self.depth_transform(depth)
        
        if edge is not None:
            edge = self.edge_transform(edge)
            return image, gt, depth, edge
        
        return image, gt, depth

    def filter_files(self):
        assert len(self.images) == len(self.gts) and len(self.depths) == len(self.images) \
               and len(self.depths) == len(self.gts)
        images = []
        gts = []
        depths = []
        for img_path, gt_path, depth_path in zip(self.images, self.gts, self.depths):
            img = Image.open(img_path)
            gt = Image.open(gt_path)
            depth = Image.open(depth_path)
            if img.size == gt.size and img.size == depth.size:
                images.append(img_path)
                gts.append(gt_path)
                depths.append(depth_path)
        self.images = images
        self.gts = gts
        self.depths = depths

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
    
    def depth_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def __len__(self):
        return self.size

# solve dataloader random bug
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)

# dataloader for training
def get_train_loader(image_root, gt_root, depth_root, edge_root, batchsize, trainsize, shuffle=True, num_workers=12, pin_memory=True):
    dataset = DepthRGBDataset(image_root, gt_root, depth_root, edge_root, trainsize)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory,
                                  worker_init_fn=seed_worker)
    print("train depth root:", depth_root)
    print("Train set: {}".format(len(dataset)))
    return data_loader

# dataloader for training
def get_train_loader_root(root, batchsize, trainsize, shuffle=True, num_workers=12, pin_memory=True):
    dataset = ImageFolder(root, trainsize)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  )
    print("Train set: {}".format(len(dataset)))
    return data_loader


class TestDataset(data.Dataset):
    def __init__(self, data_root, train_size):
        self.trainsize = train_size
        self.image_root = os.path.join(data_root, 'Imgs/')
        self.gt_root = os.path.join(data_root, 'GT/')
        self.depth_root = os.path.join(data_root, 'DepthV3/')
        print("test depth root:", self.depth_root)

        self.image_names = [f for f in os.listdir(self.image_root) if f.endswith('.jpg')]
        self.images = [self.image_root + f for f in os.listdir(self.image_root) if f.endswith('.jpg')]
        self.gts = [self.gt_root + f for f in os.listdir(self.gt_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.depths = [self.depth_root + f for f in os.listdir(self.depth_root) if f.endswith('.jpg') or f.endswith('.png')]

        self.image_names = sorted(self.image_names)
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.depths = sorted(self.depths)

        self.length = len(self.images)
        self.img_transform = transforms.Compose([
            transforms.Resize((train_size, train_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.depth_transform = transforms.Compose([
            transforms.Resize((train_size, train_size)),
            transforms.ToTensor()])

        self.gt_transform = transforms.Compose([
            transforms.Resize((train_size, train_size)),
            transforms.ToTensor()])

    
    def __getitem__(self, index):
        image_name = self.image_names[index]
        image = self.rgb_loader(self.images[index])
        gt = self.binary_loader(self.gts[index])
        depth = self.depth_loader(self.depths[index]) 

        w, h = image.size

        image = self.img_transform(image)
        gt = self.gt_transform(gt)
        depth = self.depth_transform(depth)

        return image, gt, depth, w, h, image_name

    def __len__(self):
        return self.length

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
    
    def depth_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

# dataloader for testing
def get_test_loader(data_root, trainsize, batchsize=1, shuffle=False, num_workers=12, pin_memory=True):
    dataset = TestDataset(data_root, trainsize)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batchsize,
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory,
                                  worker_init_fn=seed_worker)
    return data_loader