# this walks through building and training CNNs in PyTorch including image segmentation and unsupervised image denoising

import torch
from skimage import io, transform
import numpy as np
import torchvision.transforms as T
import matplotlib.pyplot as plt
from PIL import Image

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

#UNet

class conv_block(nn.Module): # this makes a new layer / network piece, nn.Module is PyTorch's base class
    def __init__(self, in_channels, out_channels, kernel_size = 3, padding = 1): # the setup function, in_channels: how many channels come in, out_channels: how many feature maps you want out, kernel_size: filter is 3*3 pixels, padding=1: adds a 1 pixel border of zeros around the image so the output stays the same size as the input
        super().__init__() # runs the setup of the parent nn.Module, it is required or PyTorch won't register layers properly

        self.activation_fn = nn.ReLU() #creates a ReLU activation which turns negative numbers into 0 and keeps positive ones, this adds non-linearity so the network can learn more than straight-line relationships

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = kernel_size, padding = padding) #the first convolution which slides 3*3 filters over the image to detect patterns, it takes in_channels in and gives out_channels feature maps out
        self.bn1 = nn.BatchNorm2d(out_channels) # batch normalisation for the output of conv1, rescales each channel to have roughly mean 0 and spread 1 across the batch, this makes training faster and more stable, needs out_channels so it knows how many channels to normalise

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = kernel_size, padding = padding) # second convolution the input is now out_channels because it takes from the output of conv1, this keeps the channel count the same and refines the features further
        self.bn2 = nn.BatchNorm2d(out_channels) # batch norm for conv2's output

    def forward(self, inputs): #defines how data flows through the block, PyTorch calls this automatically when you do block(data)
        x = self.conv1(inputs) #pass the input through first convolution
        x = self.bn1(x) #normalise the result
        x = self.activation_fn(x) #apply ReLU

        x = self.conv2(x) #second convolution
        x = self.bn2(x) #normalise again
        x = self.activation_fn(x) #apply ReLU again
        return x #hand the result back


class down_block(nn.Module): #new PyTorch layer piece, this is the encoder to shrink the image
    def __init__(self, in_channels, out_channels): #setup function, only needs channel counts this time
        super().__init__() #required PyTorch setup for the parent class
        self.conv = conv_block(in_channels, out_channels) #reuses the conv_block from before, this extracts features and changes the channel count, but the image size stays the same
        self.pool = nn.MaxPool2d((2,2)) #Max pooling, it looks at each 2*2 square of pixels and keeps only the largest value, this halves the height and width and keeps the strongest features

    def forward(self, inputs): #how data flows through the block
        x = self.conv(inputs) #runs the conv block, x is the full size feature map
        p = self.pool(x) #shrink x by half, p is the pooled version
        return x,p # returns both


class up_block(nn.Module): #new PyTorch layer piece, this is the decoder and grows the image back
    def __init__(self, in_channels, out_channels): #the setup, taking channel counts
        super().__init__() #required parent setup
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size = 2, stride = 2, padding = 0) #a transposed convolution which is a learnable upsample which doubles height and width, and reduces channels from in_channels to out_channels
        self.conv = conv_block(out_channels+out_channels, out_channels) #a conv block that takes double the channels in, after upsampling you will have out_channels channels and the skip connection also has out_channels channels, the block squeezes this back down to out_channels

    def forward(self, inputs, skip): # this takes inputs (inputs [bs,30,7,7]) and skip
        x = self.up(inputs) # this upsamples to double the size, inputs [bs,20,14,14], bs is batch size
        x = torch.cat([x, skip], axis=1) # if skip is of size [bs,50,14,14]. then x is now of size [bs,70,14,14] as this glues x and skip together along the channel dimension, the decoder now sees both the upsampled features and the original fine detail
        x = self.conv(x) # run the conv block to blend the two together and bring channels down to out_channels, size stays 14*14 [bs, out_channels, 14,14]
        return x


class UNet(nn.Module): #the full network

    def __init__(self, in_channels=3, out_channels = 1, f = [64,128,256,512,1024]): #in_channels=3: RGB input, out_channels=1: one output channel, the binary mask. f: a list of how many feature channels each level uses. They double each level (64 -> 1024), because as the image shrinks, the network can afford more channels.
        super().__init__() # required parent setup

        #f = [8,8,8,8,8]

        self.encoder1 = down_block(in_channels, f[0]) #first down block 3->64 channels
        self.encoder2 = down_block(f[0],f[1]) #64->128
        self.encoder3 = down_block(f[1],f[2]) #128->256
        self.encoder4 = down_block(f[2],f[3]) #256->512

        self.bottleneck = conv_block(f[3],f[4]) #the bottom of the u, it is a plain conv_block going from 512 to 1024, the image is the smallest here and channels are the highest

        self.decoder1 = up_block(f[4],f[3]) #first up block: 1024->512
        self.decoder2 = up_block(f[3],f[2]) #512->256
        self.decoder3 = up_block(f[2],f[1]) #256->128
        self.decoder4 = up_block(f[1],f[0]) #128->64

        self.outputs = nn.Conv2d(f[0], out_channels, kernel_size = 1, padding = 0) #1*1 convolution, looks at each pixel on its own and squashes the 64 channels down to 1, this is the final layer
        self.sigmoid_layer = nn.Sigmoid() #squashes every value into the range 0 to 1, so each pixel becomes a probability of foreground

    def forward(self, inputs): # data flow
        c1, p1 = self.encoder1(inputs) #each down block contains c (full size saved for skips) and p (pooled, passed on)
        c2, p2 = self.encoder2(p1)
        c3, p3 = self.encoder3(p2)
        c4, p4 = self.encoder4(p3) #you end up with four saved c copies for later

        bn = self.bottleneck(p4) #pass the smallest version through the bottleneck

        d1 = self.decoder1(bn, c4) #this enlarges bn and glues on c4, the skip from matching level
        d2 = self.decoder2(d1, c3)
        d3 = self.decoder3(d2, c2)
        d4 = self.decoder4(d3, c1)#using the skips in reverse order, the deepest decoder pairs with the deepest encoder, which is what makes it a u

        outputs = self.outputs(d4) #1*1 conv: 64 channels to 1
        outputs = self.sigmoid_layer(outputs) # squash to 0-1

        plot = True #this prints the shape at every stage so you can see the u (for learning purposes)
        if plot:
            print('Input shape', inputs.shape)
            print('After layer 1', p1.shape)
            print('After layer 2', p2.shape)
            print('After layer 3', p3.shape)
            print('After layer 4', p4.shape)
            print('After bn', bn.shape)
            print('After layer 6', d1.shape)
            print('After layer 7', d2.shape)
            print('After layer 8', d3.shape)
            print('After layer 9', d4.shape)
            print('Output shape', outputs.shape)
        return outputs

UNet = UNet() #creates an instance of the network which overwrites the class name so UNet is now the model not the blueprint

x = torch.zeros([1,3,256,256]) #a fake image to test
y = UNet(x) # runs it through the network which triggers all shape prints

#Segmentation

def get_paths(base_path='DRIVE/'): #defines the function, base_path is the main dataset folder, defaulting to DRIVE/
    train_im_paths = [] #an empty list that will hold the paths to the training images
    train_gt_paths = [] #empty list for the ground truths
    test_im_paths = [] #same but for test
    test_gt_paths = []

    for i in range(21, 41): #this loops through the numbers 21 to 40 which is 20 training images
        train_im_paths.append(base_path + 'training/images/%d_training.tif'%(i)) #builds one file path and adds it to the list, base_path + '...' joins the strings together, %d is a placeholder that gets replaced by the number i, .tif is the image file format
        train_gt_paths.append(base_path + 'training/1st_manual/%d_manual1.gif'%(i)) #1st_manual means the first expert's hand-drawn segmentation and .gif is the file format

    for i in range(1, 21): #loops through images 1 to 20 for the test set
        test_im_paths.append(base_path + 'test/images/%d_test.tif'%(i)) #builds test image paths
        test_gt_paths.append(base_path + 'test/1st_manual/%d_manual1.gif'%(i)) # builds test mask paths

    train_paths = [train_im_paths,train_gt_paths] #bundles the two training lists into one, train_paths[0] is the images and train paths[1] is the masks
    test_paths = [test_im_paths,test_gt_paths] #same for test set
    return train_paths, test_paths #hands both bundles back

def read_and_resize(im_paths, gt_paths, resize=(256, 256, 1)): #defines the function, im_paths path to an image file, gt_paths path to its ground truth mask file, resize: the target shape - 256 tall, 256 wide & 1 channel (greyscale)
    imgs = io.imread(im_paths, 1) #opens the image file and loads it as a NumPy array, io is skimage.io, 1 is the second argument as_grey which means convert to greyscale
    gts = io.imread(gt_paths, 1) #same thing but for masks

    imgs = transform.resize(imgs, resize) #resizes the image to 256*256*1 using skimage.transform, it also converts pixel values from 0-255 into floats between 0 and 1, resizing matters because the network needs every image to be the same size
    gts = transform.resize(gts, resize) #resizes the mask the same way, because resizing blends pixels the mask can end up with in between grey values, which is why customdataset later rethresholds its labels

    return imgs, gts #hands back both the resized image and mask

class CustomDataset(torch.utils.data.Dataset): #makes dataset by inheriting from PyTorch's Dataset, this lets a dataloader use it later
    def __init__(self, paths): #setup function, paths is the bundle from get_paths(): [image_paths, mask_paths]
        # TODO
        # 1. Initialize file paths or a list of file names.
        self.im_paths = paths[0] #stores the list of image paths
        self.gt_paths = paths[1] #stores the list of mask paths
        self.preprocesses = T.Compose([ #this builds a mini pipeline, compose runs the steps in order
            T.Resize((256,256)), #makes every image 256*256
            T.ToTensor(), #converts the image into a PyTorch Tensor, rearranges it to [channels, height, width] and scales pixel values from 0-255 down to 0-1
        ])
        pass
    def __getitem__(self, index): #example dataset[3] runs with index = 3
        # TODO
        # 1. Read one data from file (e.g. using numpy.fromfile, PIL.Image.open).
        image = Image.open(self.im_paths[index]) #opens the image file at the position using PIL, this is where the actual file gets loaded, not earlier
        label = Image.open(self.gt_paths[index]) #opens the matching mask, same index so it's the right pair
        # 2. Preprocess the data (e.g. torchvision.Transform).

        image = self.preprocesses(image) #resizes the image and converts it to a tensor, the shape becomes [1,256,256]
        label = self.preprocesses(label) #this does the same to the mask

        #Ensure gt is binary
        label[label>.5] = 1 #any mask pixel brighter than 0.5 becomes exactly 1
        label[label<=.5]=0 #anything else becomes exactly 0
        # 3. Return a data pair (e.g. image and label).
        return image, label #returns 1 image and mask pair

    def __len__(self): #PyTorch calls this to ask how many samples exist
        return len(self.im_paths) #the number of image paths


train_paths, test_paths = get_paths() #gets path lists
# if you get a FileNotFoundError, use the full path instead, e.g.
# train_paths, test_paths = get_paths('/Users/hannahconstantine/Documents/Projects/DRIVE/')

custom_dataset = CustomDataset(train_paths) #creates the training dataset from the training paths
train_loader = torch.utils.data.DataLoader(dataset=custom_dataset,
                                           batch_size=4,
                                           shuffle=True) #wraps the dataset so it hands out data in batches of 4 pairs at a time in shuffled order each epoch, this is what your training loop loops over

print(train_paths[0]) #prints the list of 20 image paths
print(train_paths[1]) #prints the list of 20 training mask paths, check that both lists match up

print(train_loader) #prints the DataLoader object - just confirms it exists
data_iter = iter(train_loader) #turns dataloader into iterator which you can pull items from one at a time
image,label = next(data_iter) #pulls out the first batch: 4 images and their 4 masks (next(data_iter) replaces the old data_iter.next() which newer PyTorch removed)
print(image.size()) #torch.Size([4, 3, 256, 256]), meaning 4 images, 3 colour channels, 256 tall and 256 wide
print(label.size()) #torch.Size([4, 1, 256, 256]), meaning 4 masks, 1 channel each (black and white).

label = torch.squeeze(label) #squeeze removes any dimension of size 1 so it disappears
print(label.size()) # just removes the channel dimension (1)

im,label = custom_dataset[1] #gets sample number 1 directly & this calls __getitem__(1)
print(im.size()) #prints torch.Size([3, 256, 256]), one image with no batch dimension
print(label.size()) #prints torch.Size([1, 256, 256])

plt.figure() #creates a new blank plot window
plt.subplot(1,2,1) #splits the plot into 1 row, 2 columns and selects the first slot
plt.imshow(im.permute(1, 2, 0)) #displays the retina image, permute() reorders the dimensions: PyTorch stores images as[channels, height, width], Matplotlib expects [height, width, channels], so permute(1,2,0) means put old dimension 1 then old 2 then old 0 to convert
plt.subplot(1,2,2) #selects the second slot
plt.imshow(label[0,:,:]) #displays the mask label[0,:,:] grabs the first (only) channel, giving a 2D [256, 256] array that matplotlib can show. The 0 selects the channel, and the :,: means "all rows, all columns"

class CNN(nn.Module): #a new network inheriting from nn.Module
    def __init__(self,img_size,in_channels,out_channels):
        super(CNN, self).__init__() #required parent setup
        f = [10,20,30,20,10,out_channels] #a list of how many feature channels each layer uses
# Input to conv1 will be image of shape [batch_size,1,img_size,img_size]
        self.conv1 = nn.Sequential(    #each self.convX=nn.Sequential builds several layers into one block, data passes through them in order
            nn.Conv2d(in_channels=in_channels,out_channels=f[0],kernel_size=(3,3),padding=1), # a 3*3 convolution that takes in in_channels in and gives 10 feature maps, padding=1 keeps the size the same
            nn.ReLU(), #turns negatives into 0
            nn.MaxPool2d(kernel_size=(2,2)) #halves the height and width
        )
        self.conv2 = nn.Sequential(  #conv 10 -> 20 channels
            nn.Conv2d(in_channels=f[0],out_channels=f[1],kernel_size=(3,3),padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2))
        )
        self.conv3 = nn.Sequential( #2 convolutions in a row 20 -> 30 then 30 -> 30, no pooling so size stays the same
            nn.Conv2d(in_channels=f[1],out_channels=f[2],kernel_size=(3,3),padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=f[2],out_channels=f[2],kernel_size=(3,3),padding=1),
            nn.ReLU()
        )
        self.conv4 = nn.Sequential( #30->20 channels
            nn.Conv2d(in_channels=f[2],out_channels=f[3],kernel_size=(3,3),padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2)) #doubles the height and width, simply stretches the image

        self.conv5 = nn.Sequential( #conv (20->10), ReLU, then upsample again
            nn.Conv2d(in_channels=f[3],out_channels=f[4],kernel_size=(3,3),padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2))


        self.conv6 = nn.Sequential(
            nn.Conv2d(in_channels=f[4],out_channels=f[5],kernel_size=(1,1)), #1*1 convolution, 10 channels -> out channels
            nn.Sigmoid() #squashes values into 0 to 1
        )


    def forward(self, x,plot=False): #PyTorch runs this automatically when you do model(data), x is the input images, plot=False is an optional switch & by default it is off so nothing gets printed, if you call model(x, plot=True), it prints the shapes.

        x1 = self.conv1(x) #pass the input through block 1
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        x5 = self.conv5(x4)
        x6 = self.conv6(x5) #block 6 - the final output

        if plot: #can only run printing below through this line
            print('Input shape', x.shape) #this block of coding prints the shape at every stage, so you can watch the image shrink and grow
            print('After layer 1', x1.shape)
            print('After layer 2', x2.shape)
            print('After layer 3', x3.shape)
            print('After layer 4', x4.shape)
            print('After layer 5', x5.shape)
            print('After layer 6', x6.shape)

        return x6 #hands back the final result

model = CNN(img_size=256,in_channels=3, out_channels=1) #Creates the network. 3 channels in (RGB retina photo), 1 channel out (the mask). img_size is passed but never used inside the class.

learning_rate = 0.001 # this is how big the steps are when the network updates its weights, too big and it will jump around and never settle, too small and it will take forever to learn, 0.001 is a common starting point for Adam optimizer

optimizer = optim.Adam(model.parameters(), lr = learning_rate) #The optimizer is what actually updates the weights, model.parameters() tells it which numbers (weights) it's allowed to change and lr=learning_rate sets the step size
loss_func = nn.BCELoss() #the loss function measures how wrong the prediction is, BCE compares each predicted pixel with the true pixel, the further off the bigger the loss.

from torch.autograd import Variable

num_epochs = 200 #one epoch means the network has seen every training image once, 200 epochs means it will see every image 200 times, this is a common starting point for small datasets

def train(num_epochs, model, train_loader): #wraps the training process in a function

    model.train() #puts the model into training mode, this is important for some layers like dropout and batchnorm which behave differently during training and testing

    # Train the model
    total_step = len(train_loader) #number of batches per epoch

    for epoch in range(num_epochs): #repeats once per epoch
        for i, (images, labels) in enumerate(train_loader): #this goes through the data one batch at a time, train_loader hands out batches of 4 and enumerate gives a counter i

            # gives batch data, normalize x when iterate train_loader
            b_x = Variable(images)   # batch x
            b_y = Variable(labels)   # batch y
            output = model(b_x)
            #loss = loss_func(torch.squeeze(output), torch.squeeze(b_y))
            loss = loss_func(output, b_y)

            # clear gradients for this training step
            optimizer.zero_grad() #clears old gradients, PyTorch accumulates gradients so you need to clear them out before each step

            # backpropagation, compute gradients
            loss.backward()                # apply gradients
            optimizer.step()   # updates the weights using those gradients, nudging the model toward a lower loss.

            if (i+1) % 2 == 0: #every 2 batches, print the current epoch, batch, and loss
                print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                       .format(epoch + 1, num_epochs, i + 1, total_step, loss.item()))



train(num_epochs, model, train_loader)

test_dataset = CustomDataset(test_paths) # Builds the dataset from the 20 test images, which the model never saw during training.
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, #loader for the test set
                                           batch_size=4,
                                           shuffle=True)
dataset = test_dataset

with torch.no_grad(): #turns off gradient tracking which saves memory and speeds up computations, you don't need gradients for testing
    figure = plt.figure(figsize=(10, 8))
    rows = 2 #show 2 examples
    for i in range(0, rows):
        sample_idx = torch.randint(len(dataset), size=(1,)).item() #random test image number between 0 and 19. .item() turns the 1-element tensor into a plain number
        img, label = dataset[sample_idx] #gets the image and mask from the dataset, this calls __getitem__() in CustomDataset
        b_x = img.unsqueeze(0) #adds a batch dimension so the shape is [1,3,256,256] instead of [3,256,256], the network expects a batch dimension even if it's just 1 image
        output = model(b_x) #predict the mask

        figure.add_subplot(rows, 3, 3*i + 1) #grid of rows by 3 columns, 3*i + 1 picks the slot number and each row has image | output | truth.
        plt.axis("off")
        plt.imshow(img.permute(1,2,0)) #permute reorders [C,H,W] to [H,W,C] for matplotlib
        plt.title("image")
        figure.add_subplot(rows, 3, 3*i + 2)
        plt.axis("off")
        plt.imshow(torch.squeeze(output), cmap="gray") #squeeze removes the size-1 dimensions to leave a 2D [256,256]. cmap="gray" shows it in black and white. Note the output is PROBABILITIES (0 to 1), so shades of grey not pure black and white
        plt.title("model output")
        figure.add_subplot(rows, 3, 3*i + 3)
        plt.axis("off")
        plt.imshow(torch.squeeze(label), cmap="gray")
        plt.title("ground truth")
    plt.show()

#Image denoising with MNIST

from torchvision import datasets
from torchvision.transforms import ToTensor #Imports for loading the built-in MNIST dataset

train_data = datasets.MNIST(
    root = 'data',
    train = True,
    transform = ToTensor(), #converts images to tensors
    download = True) #downloads if not there yet
test_data = datasets.MNIST(
    root = 'data',
    train = False,
    transform = ToTensor()
)
train_imgs = train_data.data
print(train_imgs.shape)
train_imgs = train_imgs.numpy() # pixel of 0 is black, pixel of 255 is white
# store the clean images before adding noise
train_imgs0 = train_imgs/255.0 # [0,1]

test_imgs = test_data.data
test_imgs = test_imgs.numpy()
test_imgs0 = test_imgs/255.0

sigma = 70/255.0 # noise level
train_imgs = (train_imgs/255.0 + np.random.normal(0,sigma,train_imgs.shape)).clip(0,1) # +: scale to 0 to 1, add the noise to the clean image. This is the x = u + ε, np.random.normal(0, sigma, shape): random Gaussian noise (mean 0, spread sigma) the same shape as the images
test_imgs = (test_imgs/255.0 + np.random.normal(0,sigma,test_imgs.shape)).clip(0,1) #any value below 0 or above 1 gets forced back into range


fig = plt.figure()
plt.subplot(1,2,1) #left plot, clean first digit
plt.imshow(train_imgs0[0],cmap='gray')
plt.subplot(1,2,2) #right plot, noisy first digit
plt.imshow(train_imgs[0],cmap='gray')
plt.show() #displays both clean and noisy images side by side

model = CNN(img_size=28, in_channels=1, out_channels = 1).to(device) #new CNN, replacing the segmentation model, it takes 1-channel 28×28 input and gives 1-channel output. .to(device) moves it onto the GPU if you have one

learning_rate = 0.001

optimizer = optim.Adam(model.parameters(), lr = learning_rate)
optimizer #a new optimiser for the new model, it will update the weights of the denoising CNN

total_step = len(train_imgs) #prints 60000, then the shape (60000, 28, 28)
print(total_step)
train_imgs.shape

loaders = {
    'train' : torch.utils.data.DataLoader(train_imgs,
                                          batch_size=100, #100 images at a time
                                          shuffle=True, #random order each epoch
                                          num_workers=0), #0 = load data in the main process (num_workers=1 breaks on a Mac when running a script)

    'test'  : torch.utils.data.DataLoader(test_imgs,
                                          batch_size=100,
                                          shuffle=True,
                                          num_workers=0),
}
loaders

# Loss Function

# the shifts use ... so they always act on the last two dimensions (height, width), which works for [batch, channel, height, width] images

def up_shift(f): #takes an image f (grid of pixels)
    g = torch.zeros_like(f) #makes an empty grid g of the same shape filled with 0
    g[..., :-1, :] = f[..., 1:, :] #moves everything up one row
    g[..., -1, :] = f[..., -1, :]# keeps the last row the same, so the image doesn't shrink
    return g #shows shifted image. g

def down_shift(f):
    g = torch.zeros_like(f)
    g[..., 1:, :] = f[..., :-1, :] #mirror image, moves everything down one row
    g[..., 0, :] = f[..., 0, :] #copies first row to handle edge
    return g

def left_shift(f):
    g = torch.zeros_like(f)
    g[..., :, :-1] = f[..., :, 1:] #moves everything left one column
    g[..., :, -1] = f[..., :, -1] #copies last column to handle edge
    return g

def right_shift(f):
    g = torch.zeros_like(f)
    g[..., :, 1:] = f[..., :, :-1] #moves everything right one column
    g[..., :, 0] = f[..., :, 0] #copies first column to handle edge
    return g


def grad(f):
    f_x = (left_shift(f) - right_shift(f))/2 #The horizontal gradient: the pixel to the right minus the pixel to the left, divided by 2. A big number means a sharp horizontal change, like an edge or noise
    f_y = (down_shift(f) - up_shift(f))/2 #The vertical gradient: the pixel below minus the pixel above, divided by 2. A big number means a sharp vertical change, like an edge or noise

    return torch.sqrt(f_x**2 + f_y**2 + 1e-7) #The overall gradient size at each pixel

class denoising_loss(nn.Module):
    def __init__(self):
        super().__init__() #empty setup, no layers to register, but still needs the parent class setup

    def forward(self, denoised, noisy, lambdaP): #Takes the network's output (denoised), the original noisy input (noisy), and the balance weight lambdaP (λ)

        TV_term = grad(denoised) #The smoothness term: how jagged the output is. Noise makes it big.

        Fit_Term = (denoised-noisy)**2 #The fidelity term: squared difference between the output and the noisy input, at each pixel

        loss = TV_term.mean() + (lambdaP/2)*Fit_Term.mean() #Averages each term across all pixels, then combines them: smoothness + (λ/2) × fidelity. This matches the formula in the lecture, using means instead of sums.

        return loss



from torch.autograd import Variable
num_epochs = 10
lambdaP = 8 #Bigger keeps the output closer to the noisy input, smaller gives more smoothing
loss_func = denoising_loss() #creates loss and replaces the old BCE loss, it will now compute the total variation + fidelity loss
def train(num_epochs, model, loaders):

    model.train()

    # Train the model
    total_step = len(loaders['train']) #Training mode, and the number of batches. 60,000 ÷ 100 = 600 steps per epoch

    for epoch in range(num_epochs): #loops over epochs then batches
        for i, images in enumerate(loaders['train']): #Loops over epochs, then batches. Note it's just images, with no labels, since this is unsupervised

            # gives batch data, normalize x when iterate train_loader
            b_x = Variable(images, requires_grad=True).to(device)   # batch x. b_x is of shape [100,28,28]
            #print(b_x.shape)
            b_x = b_x.unsqueeze(1) # make dimensions [100,1,28,28], rather than [100,28,28]
            #print(b_x.shape)
            output = model(b_x.float()) #.float() converts the NumPy 64-bit values to 32-bit, which PyTorch layers need

            #print(output.shape)
            loss = loss_func(output,b_x,lambdaP) #Compares the output with the noisy input itself (no clean answer is used) and applies the smoothness term

            # clear gradients for this training step
            optimizer.zero_grad()

            # backpropagation, compute gradients
            loss.backward()                # apply gradients
            optimizer.step()

            if (i+1) % 100 == 0:
                print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                       .format(epoch + 1, num_epochs, i + 1, total_step, loss.item()))



train(num_epochs, model, loaders)

with torch.no_grad(): #no training so no gradient tracking
    #Plot multiple
    figure = plt.figure(figsize=(15, 12))
    cols, rows =4,4
    for i in range(1, int((cols * rows)/2) + 1): #loops i = 1 to 8, each loop uses 2 slots (noisy and denoised), so 8 examples fill the grid
        sample_idx = torch.randint(len(test_imgs), size=(1,)).item() #random test image number
        noisy, clean = test_imgs[sample_idx], test_imgs0[sample_idx] #gets the noisy and clean images, but the clean one is not used for training, just for display
        noisy = noisy[np.newaxis,np.newaxis,:,:] #[1,1,height,width]
        b_x = torch.from_numpy(noisy).float() #NumPy to a PyTorch tensor, converted to 32-bit
        b_x = b_x.to(device) #Move it to the same device as the model
        output = model(b_x)
        output = output.cpu() #Denoise it, then move the result back to the CPU, since matplotlib needs that.

        figure.add_subplot(rows,cols,2*i - 1)
        plt.title('noisy input')
        plt.axis("off")
        plt.imshow(noisy.squeeze(),cmap="gray") #removes the size-1 dimensions to leave a 2d image

        figure.add_subplot(rows,cols,2*i)
        plt.title('net denoised')
        plt.axis("off")
        plt.imshow(output.squeeze(),cmap="gray")

    plt.show()

#Homework
class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice = (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)

        return 1 - dice


# Fresh segmentation model, optimizer, and DICE loss
model = CNN(img_size=256, in_channels=3, out_channels=1)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_func = DiceLoss()

num_epochs = 200


def train_seg(num_epochs, model, train_loader):
    model.train()
    total_step = len(train_loader)

    for epoch in range(num_epochs):
        for i, (images, labels) in enumerate(train_loader):
            output = model(images)
            loss = loss_func(output, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (i + 1) % 2 == 0:
                print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                      .format(epoch + 1, num_epochs, i + 1, total_step, loss.item()))


train_seg(num_epochs, model, train_loader)


# Test and plot
test_dataset = CustomDataset(test_paths)
dataset = test_dataset

with torch.no_grad():
    figure = plt.figure(figsize=(10, 8))
    rows = 2
    for i in range(0, rows):
        sample_idx = torch.randint(len(dataset), size=(1,)).item()
        img, label = dataset[sample_idx]
        b_x = img.unsqueeze(0)
        output = model(b_x)

        figure.add_subplot(rows, 3, 3 * i + 1)
        plt.axis("off")
        plt.imshow(img.permute(1, 2, 0))
        plt.title("image")

        figure.add_subplot(rows, 3, 3 * i + 2)
        plt.axis("off")
        plt.imshow(torch.squeeze(output), cmap="gray")
        plt.title("model output (DICE)")

        figure.add_subplot(rows, 3, 3 * i + 3)
        plt.axis("off")
        plt.imshow(torch.squeeze(label), cmap="gray")
        plt.title("ground truth")
    plt.show()