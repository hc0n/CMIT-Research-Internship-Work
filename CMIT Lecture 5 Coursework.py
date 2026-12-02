CMIT Lecture 5 Coursework

import math
import numpy as np
import torch
from matplotlib import pyplot as plt

#PyTorch Tensors 
# Tensor = n-dimensional array of numbers. Like a NumPy array, but it can live on the GPU and track gradients.
#Attributes of a Tensor:
# shape = size of each dimension, dtype = number type, device = CPU or GPU
#Basic Operations in the Tensor API:
# Elementwise ops (x+y, x*y, x.abs()) do the same maths on every element. * is NOT matrix multiplication.
# Most ops return a NEW tensor. Methods ending in _ (e.g. x.mul_(2)) change the tensor IN PLACE.
# Reductions (sum, max, min, mean) shrink the tensor; choose the axis with dim=n.
# min() and sort() return (values, indexes).


#initialising a tensor directly from data 
data = [[1, 2],[3, 4]]
x_data = torch.tensor(data)
print(x_data)


#initialising a tensor from a NumPy array
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
print(x_np)

#initialising a tensor from another tensor 
x_ones = torch.ones_like(x_data) # retains the properties of x_data
print(f"Ones Tensor: \n {x_ones} \n")

x_rand = torch.rand_like(x_data, dtype=torch.float) # overrides the datatype of x_data
print(f"Random Tensor: \n {x_rand} \n")

#initialising a tensor with random or constant values
shape = (2,3)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)

print(f"Random Tensor: \n {rand_tensor} \n")
print(f"Ones Tensor: \n {ones_tensor} \n")
print(f"Zeros Tensor: \n {zeros_tensor}")

#Attributes of a Tensor
tensor = torch.rand(3,4)

print(f"Shape of tensor: {tensor.shape}")
print(f"Datatype of tensor: {tensor.dtype}")
print(f"Device tensor is stored on: {tensor.device}")

#Basic Operations in the Tensor API

# Make a vector of 101 equally spaced numbers from 0 to 5.
x = torch.linspace(0, 5, 101)

# Print the first five things in x.
print(x[:5])

# Todo: Print the last five things in x (instead of the first five)
print(x[-5:])

# Do some vector computations.
y1, y2 = x.sin(), x ** x.cos()
y3 = y2 - y1
y4 = y3.min()

# Print and plot some answers.
print(f'The shape of x is {x.shape}')
print(f'The shape of y1=x.sin() is {y1.shape}')
print(f'The shape of y2=x ** x.cos() is {y2.shape}')
print(f'The shape of y3=y2 - y1 is {y3.shape}')
print(f'The shape of y4=y3.min() is {y4.shape}, a zero-d scalar')

plt.plot(x, y1, 'red', x, y2, 'blue', x, y3, 'green')
plt.axhline(y4, color='green', linestyle='--')
plt.show()

# Todo: Plot y3 clamped between 0.0 and 1.0.
plt.plot(x, y3.clamp(0.0, 1.0))   # values below 0 become 0, above 1 become 1
plt.show()

# TODO make x of size (2,3,4,5), and print three rearrangements of x
# Hint: step 1: Permute dimensions. step 2: Reshape
#Image data convention: [batch, channel, y (row), x (column)]
# permute = reorder axes, view = reshape. Both are fast (no data copied).
# If view fails after a permute, use .reshape() (or .contiguous() first).
x = torch.randn(2, 3, 4, 5)       # 2 images, 3 channels, 4 rows, 5 columns
print(x)                          # 1) the original
print(x.permute(0, 1, 3, 2))      # 2) swap last two dims -> shape (2,3,5,4)
print(x.view(2, 60))              # 3) flatten each image into 60 numbers
# Indexing and slicing works like NumPy. tensor[0] = first row, tensor[:, 0] = first column, tensor[:, -1] = last column.
tensor = torch.ones(4, 4)
print(f"First row: {tensor[0]}")
print(f"First column: {tensor[:, 0]}")
print(f"Last column: {tensor[:, -1]}")
tensor[:,1] = 0
print(tensor)

#Joining Tensors 
# cat glues along an EXISTING dimension (no new dim). stack creates a NEW dimension.
t1 = torch.cat([tensor, tensor, tensor], dim=0) # Concatanates along dimension
print(tensor)
print(tensor.shape)
print(t1)
print(t1.shape)

t2 = torch.stack([tensor, tensor, tensor], dim=1) # Creates new dimension
print(tensor)
print(tensor.shape)
print(t2)
print(t2.shape)

#Empty Dimensions
# unsqueeze(0) adds a size-1 dimension at position 0, squeeze(0) removes it. Shape (4,4) <-> (1,4,4)
t3 = tensor.unsqueeze(0)
print(tensor.shape)
print(t3.shape)
print(t3)
t4 = t3.squeeze(0)
print(tensor.shape)
print(t4.shape)
print(t4)

#Arithmetic Operations
# @, .matmul() and torch.matmul() are all matrix multiplication. out=y3 writes the result into an existing tensor.
# This computes the matrix multiplication between two tensors. y1, y2, y3 will have the same value
# ``tensor.T`` returns the transpose of a tensor
tensor = torch.Tensor([[1,2,5],[3,4,6]])
print(tensor.shape)

y1 = tensor @ tensor.T
y2 = tensor.matmul(tensor.T)
y3 = torch.rand_like(y1)
torch.matmul(tensor, tensor.T, out=y3)
print(y1, y1.shape)
print(y2, y2.shape)
print(y3, y3.shape)

# This computes the element-wise product. z1, z2, z3 will have the same value

tensor = torch.Tensor([[1,2,5],[3,4,6]])
z1 = tensor * tensor
z2 = tensor.mul(tensor)
z3 = torch.rand_like(tensor)

torch.mul(tensor, tensor, out=z3)
print(tensor)
print(z1, z1.shape)
print(z2)
print(z3)
# Single-element tensors: .item() converts to a normal Python number
agg = tensor.sum()
print(agg, type(agg), agg.dtype)
print(agg.shape)
agg_item = agg.item()
print(agg_item, type(agg_item))

#Einsum 
# Label each axis with a letter. Before -> are the inputs, after -> is the output. 'ij, jk -> ik' is matrix multiplication
A = torch.randn(2,5)
B = torch.randn(5,3)

# Uncomment to see ordinary matrix multiplication
# print(torch.mm(A, B))

# Ordinary matrix multiplication written as an einsum
print(torch.einsum('ij, jk -> ik', A, B))

#Broadcasting
# PyTorch stretches smaller tensors to match bigger ones (without copying).
# Rule: line shapes up from the RIGHT. Each pair of sizes must be equal, or one is 1, or one is missing.
x=torch.empty(5,7,3)
y=torch.empty(5,7,3)
# same shapes are always broadcastable (i.e. the above rules always hold)

x=torch.empty((0,))
y=torch.empty(2,2)
# x and y are not broadcastable, because x does not have at least 1 dimension

# can line up trailing dimensions
x=torch.empty(5,3,4,1)
y=torch.empty(  3,1,1)
# x and y are broadcastable.
# 1st trailing dimension: both have size 1
# 2nd trailing dimension: y has size 1
# 3rd trailing dimension: x size == y size
# 4th trailing dimension: y dimension doesn't exist

# but:
x=torch.empty(5,2,4,1)
y=torch.empty(  3,1,1)
# x and y are not broadcastable, because in the 3rd trailing dimension 2 != 3

# can line up trailing dimensions to make reading easier
x=torch.empty(5,1,4,1)
y=torch.empty(  3,1,1)
print((x+y).size())

# but not necessary:
x=torch.empty(1)
y=torch.empty(3,1,7)
print((x+y).size())

x=torch.empty(5,2,4,1)
y=torch.empty(3,1,1)
# print((x+y).size())

#PyTorch Autograd
# requires_grad=True makes PyTorch record every operation (a computation graph).
# autograd.grad needs ONE number to differentiate, which is why we use y.sum().
# .detach() = "stop tracking", needed before plotting.
x = torch.linspace(0, 5, 100,
          requires_grad=True)
y = (x**2).cos()
s = y.sum()

[dydx] = torch.autograd.grad(s, [x])


plt.plot(x.detach(), y.detach(), label='y')
plt.plot(x.detach(), dydx, label='dy/dx')
plt.legend()
plt.show()

#Plot the polynomial y = x^3 - 6x^2 + 8x and its derivative instead of y=cos(x^2)

# TODO: set y to the given polynomial of x
x = torch.linspace(0, 5, 100, requires_grad=True)
y = x**3 - 6*x**2 + 8*x

# TODO: use autograd to compute the derivative
[dydx] = torch.autograd.grad(y.sum(), [x])

# TODO: plot the results.
plt.plot(x.detach(), y.detach(), label='y')
plt.plot(x.detach(), dydx, label='dy/dx')
plt.legend()
plt.show()

#Backdrop & In-place gradienrs 
# backward() stores gradients in x.grad (same shape as x). Typically used for training networks.
x = torch.linspace(0, 5, 100, requires_grad=True)
y = (x**2).cos()
y.sum().backward()   # populates the grad attribute below.
print(x.grad)

plt.plot(x.detach(), y.detach(), label='y')
plt.plot(x.detach(), x.grad, label='dy/dx')
plt.legend()
plt.show()

#Accumulating and zeroing  grad
.backward() ADDS to the old .grad instead of replacing it,
# so you must zero it before each new backward pass.
x = torch.tensor([1.0, 2.0], requires_grad=True)
(x**2).sum().backward()
print(x.grad)      # tensor([2., 4.])
(x**2).sum().backward()
print(x.grad)      # tensor([4., 8.])  <- added to the old one!
x.grad.zero_()     # reset to zero (optimizers do this with optimizer.zero_grad())
(x**2).sum().backward()
print(x.grad)      # tensor([2., 4.]) again

#Saving memory on inference 
# If you're not training, turn off gradient tracking to save memory.
x = torch.linspace(0, 5, 100, requires_grad=True)
y = (x**2).cos()
print(y.requires_grad)        # True  (history is being stored)
with torch.no_grad():
    y2 = (x**2).cos()
print(y2.requires_grad)       # False (no history, so no .backward())
# Note: net.eval() is different. It changes dropout/batchnorm behaviour
# and does NOT turn off gradients.

#@title Run this cell to setup visualization...
# This cell defines plot_progress() which plots an optimization trace.

import matplotlib
from matplotlib import pyplot as plt

def plot_progress(bowl, track, losses):
    # Draw the contours of the objective function, and x, and y
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12, 5))
    for size in torch.linspace(0.1, 1.0, 10):
        angle = torch.linspace(0, 6.3, 100)
        circle = torch.stack([angle.sin(), angle.cos()])
        ellipse = torch.mm(torch.inverse(bowl), circle) * size
        ax1.plot(ellipse[0,:], ellipse[1,:], color='skyblue')
    track = torch.stack(track).t()
    ax1.set_title('progress of x')
    ax1.plot(track[0,:], track[1,:], marker='o')
    ax1.set_ylim(-1, 1)
    ax1.set_xlim(-1.6, 1.6)
    ax1.set_ylabel('x[1]')
    ax1.set_xlabel('x[0]')
    ax2.set_title('progress of y')
    ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax2.plot(range(len(losses)), losses, marker='o')
    ax2.set_ylabel('objective')
    ax2.set_xlabel('iteration')
    fig.show()

# OPTIMIZERS: their job is to nudge each parameter slightly in the direction that REDUCES the loss.
# Gradient descent by hand: x = x - learning_rate * x.grad
# gradient descent just subtracts the gradient
import torch

x_init = torch.randn(2)
x = x_init.clone() # copy so the original start point is kept

bowl = torch.tensor([[ 0.4410, -1.0317], [-0.2844, -0.1035]])
track, losses = [], []

for iter in range(21):
    x.requires_grad = True  # track x so we can get its gradien
    loss = torch.mm(bowl, x[:,None]).norm() # loss = size of (bowl @ x); smallest at x = 0. x[:,None] makes x a column
    loss.backward() # fills x.grad
    with torch.no_grad():
        x = x - 0.1 * x.grad # step downhill (0.1 = learning rate)
    track.append(x.detach().clone()) # save the path to plot
    losses.append(loss.detach()) # save the loss to plot

plot_progress(bowl, track, losses)

#using SGD 
# Built-in optimizer. SGD = stochastic gradient descent. momentum=0.5 keeps some of the previous direction, so movement is smoother.
# 3 steps: 1) requires_grad=True  2) create the optimizer with the parameters [x]  3) loop: loss -> zero_grad -> backward -> step
# ALWAYS zero_grad each loop, or new gradients get ADDED to old ones.
import torch

x = x_init.clone() 
x.requires_grad = True
optimizer = torch.optim.SGD([x], lr=0.1, momentum=0.5)

bowl = torch.tensor([[ 0.4410, -1.0317], [-0.2844, -0.1035]])
track, losses = [], []

for iter in range(21):
    loss = torch.mm(bowl, x[:,None]).norm() 
    optimizer.zero_grad()
    loss.backward() # fills x.grad
    optimizer.step()
    track.append(x.detach().clone())
    losses.append(loss.detach())

plot_progress(bowl, track, losses)

#using other optimisers 
# Adam adapts to the shape of the problem and works well with little tuning. You can swap it in for SGD.
# Fancier ones like LBFGS need an objective function they can call repeatedly.
# The code below uses Adam
x = x_init.clone()
x.requires_grad = True
optimizer = torch.optim.Adam([x], lr=0.1)

track, losses = [], []

for iter in range(21):
    loss = torch.mm(bowl, x[:,None]).norm()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    track.append(x.detach().clone())
    losses.append(loss.detach())

plot_progress(bowl, track, losses)
#other tricks
# 1. Learning-rate schedules: lower the learning rate during training (torch.optim.lr_scheduler, e.g. StepLR).
# 2. Multiple optimizers: use different optimizers for different parameters/objectives (e.g. GANs, two networks competing).

#pytorch neural network modules 
# nn.Module = a neural network. It is a callable function that is:
#   - Parameterized: holds trainable Parameter tensors
#   - Composed: can contain child modules
#   - Saveable/loadable
#using torch.nn.linear as a neural network 
# Linear(3, 2) computes y = Ax + b
#   A = weight (2x3 matrix), b = bias (vector of 2). 3D input -> 2D output.
# It is the basic building block of all neural networks.
net = torch.nn.Linear(3, 2)
print(net)

# PyTorch expects BATCHES, so one vector is wrapped as a batch of 1: shape (1,3), not (3,)
x = torch.tensor([[1.0, 0.0, 0.0]])
net(x) # wx+b

# 4 input vectors -> 4 output vectors (shape (4,3) in, (4,2) out)
x_batch = torch.tensor([
    [1.0, 0. , 0. ],
    [0. , 1.0, 0. ],
    [0. , 0. , 1.0],
    [0. , 0. , 0. ],
])
print(x_batch.shape)
net(x_batch)
# Weight and bias start out RANDOM, which is why the outputs look strange.
print('weight is', net.weight)
print('bias is', net.bias)

# TODO: Set the bias of the network to the zero vector.
with torch.no_grad():        # parameters have requires_grad=True, so we must pause tracking to edit them
    net.bias.zero_()
print(net.bias)

# TODO: Compare the numerical results of net(x_batch) to the parameters.
print(net(x_batch))
print(net.weight.T)
# With bias = 0, output = weight @ x. The unit vectors pick out the COLUMNS of weight,
# so the first 3 output rows equal net.weight.T, and the zero input gives [0, 0].

# lists every trainable parameter by name (just weight and bias here)
for name, param in net.named_parameters():
    print(f'{name} = {param}\n')

# state_dict = dictionary of all parameters (detached), used for saving
for k, v in net.state_dict().items():
    print(f'{k}: {v.type()}{tuple(v.shape)}')

import os
os.makedirs('checkpoints', exist_ok=True)
# save to a file
torch.save(net.state_dict(), 'checkpoints/linear.pth')
# Then later, to remember the state
# reload the saved parameters later
net.load_state_dict(torch.load('checkpoints/linear.pth'))

#training example: optimising a linear layer 
# LOSS = one number saying how wrong the network is. Here: mean squared distance from the target [1, 1].
# Goal: make the network output [1, 1] for every input.
y_batch = net(x_batch)
loss = ((y_batch - torch.tensor([[1.0, 1.0]])) ** 2).sum(1).mean()
print(f'loss is {loss}')

loss.backward()
print(f'weight is {net.weight} and grad is:\n{net.weight.grad}\n')
print(f'bias is {net.bias} and grad is:\n{net.bias.grad}\n')

# Manual training loop: forward pass -> loss -> zero_grad -> backward -> update each parameter by hand.
# p -= 0.01 * p.grad is gradient descent (0.01 = learning rate); it needs torch.no_grad().
# Expected result: weight ≈ 0, bias ≈ [1, 1], loss curve falls to ~0.
net = torch.nn.Linear(3, 2)
log = []
for _ in range(10000):
    y_batch = net(x_batch)
    loss = ((y_batch - torch.tensor([[1.0, 1.0]])) ** 2).sum(1).mean()
    log.append(loss.item())
    net.zero_grad()
    loss.backward()
    with torch.no_grad():
        for p in net.parameters():
            p[...] -= 0.01 * p.grad
print(f'weight is {net.weight}\n')
print(f'bias is {net.bias}\n')

%matplotlib inline
import matplotlib.pyplot as plt
plt.ylabel('loss')
plt.xlabel('iteration')
plt.plot(log)
plt.show()

# Realistic training: pick GPU if available, move net and data to it with .to(device),
# use random batches of 100 each step, and a ready-made optimizer (Adam), 1000 iterations.
device = 'cuda' if torch.cuda.is_available() else 'cpu'

from torch.optim import Adam
net = torch.nn.Linear(3, 2)
optimizer = Adam(net.parameters(), lr=0.01)
# Move the network, target value, and training inputs to the GPU
net.to(device)
target = torch.tensor([[1.0, 1.0]], device=device)
log = []
for _ in range(1000):
    y_batch = net(torch.randn(100, 3, device=device))
    loss = ((y_batch - target) ** 2).sum(1).mean()
    log.append(loss.item())
    net.zero_grad()
    loss.backward()
    optimizer.step()
print(f'weight is {net.weight}\n')
print(f'bias is {net.bias}\n')

plt.ylabel('loss')
plt.xlabel('iteration')
plt.plot(log)
plt.show()

# Helper that draws the target picture next to the network's output. Run it before the classifier.
# This visulaization function is used for the next example

def visualize_net(net, classify_target):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    grid = torch.stack([
        torch.linspace(-2, 2, 100)[None, :].expand(100, 100),
        torch.linspace(2, -2, 100)[:, None].expand(100, 100),
    ])
    x, y = grid
    target = classify_target(x, y)
    ax1.set_title('target')
    ax1.imshow(target.float(), cmap='hot', extent=[-2,2,-2,2])
    ax2.set_title('network output')
    score = net(grid.permute(1, 2, 0).reshape(-1, 2).to(device)).softmax(1)
    ax2.imshow(score[:,1].reshape(100, 100).detach().cpu(), cmap='hot', extent=[-2,2,-2,2])
    plt.show()

# Sequential chains layers end to end. Linear layers alone are still just ONE linear function,
# so we put a nonlinearity between them: ReLU (sets negative numbers to 0).
# Linear + ReLU repeated = Multilayer Perceptron (MLP), which can approximate any function.
# Here: 2 -> 20 -> 20 -> 2.
#using torch.nn.sequential to compose nerworks 

from collections import OrderedDict
from torch.nn import Linear, ReLU, Sequential

mlp = torch.nn.Sequential(OrderedDict([
    ('layer1', Sequential(Linear(2, 20), ReLU())),
    ('layer2', Sequential(Linear(20, 20), ReLU())),
    ('layer3', Sequential(Linear(20, 2)))
]))

print(mlp)
# You could also define the forward pass through the forward() function of nn.Module (Later in the colab)

## lists every submodule and its type
for n, c in mlp.named_modules():
    print(f'{n or "The whole network"} is a {type(c).__name__}')
# 6 parameters in total: a weight and a bias for each of the 3 Linear layers   
for name, param in mlp.named_parameters():
    print(f'{name} has shape {tuple(param.shape)}')

device = 'cpu'

#training a classifier
# Task: for a 2D point (x, y), is it ABOVE the curve y = sin(3x) (class 1) or BELOW (class 0)?
# cross_entropy = standard loss for classification.
from torch.nn.functional import cross_entropy

def classify_target(x, y):
    return (y > (x * 3).sin()).long()

mlp.to(device)
optimizer = Adam(mlp.parameters(), lr=0.01)
for iteration in range(1024):
    in_batch = torch.randn(10000, 2, device=device) # 10,000 random points each step
    target_batch = classify_target(in_batch[:,0], in_batch[:,1]) # the correct labels
    out_batch = mlp(in_batch) # network's scores for each class
    loss = cross_entropy(out_batch, target_batch)
    if iteration > 0: # iteration 0 only evaluates, no update
        mlp.zero_grad()
        loss.backward()
        optimizer.step()
    if iteration == 2 ** iteration.bit_length() - 1: # true at 0, 1, 3, 7, 15, 31... so we print progress at doubling steps
        pred_batch = out_batch.max(1)[1]  # predicted class = highest score
        accuracy = (pred_batch == target_batch).float().sum() / len(in_batch) # fraction of correct predictions
        print(f'Iteration {iteration} accuracy: {accuracy}')
        visualize_net(mlp, classify_target)

for k, v in mlp.state_dict().items():
    print(f'{k}: {v.dtype}{tuple(v.shape)}')

torch.save(mlp.state_dict(), 'checkpoints/mlp.pth')

#defining forward to create custom networks 
# When layers can't just go in a line, subclass nn.Module:
#   __init__ creates the layers (call super().__init__() first), forward() says how data flows.
# This is a RESIDUAL network (ResNet idea): the layer learns a small correction added to its input.
#   x = x + self.residual_layer2(x)   <- the "skip connection"
class MyNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = Sequential(Linear(2, 20), ReLU())
        self.residual_layer2 = Sequential(Linear(20, 20), ReLU())
        self.layer3 = Linear(20, 2)

    def forward(self, x):
        x = self.layer1(x)
        x = x + self.residual_layer2(x)
        x = self.layer3(x)
        return x

res_mlp = MyNetwork()
print(res_mlp)

# Exercise left to you: try training res_mlp just like we trained mlp above.

def classify_target(x, y):
    return (y > (x * 3).sin()).long()

res_mlp.to(device)
optimizer = Adam(res_mlp.parameters(), lr=0.01)
for iteration in range(1024):
    in_batch = torch.randn(10000, 2, device=device)
    target_batch = classify_target(in_batch[:,0], in_batch[:,1])
    out_batch = res_mlp(in_batch)
    loss = cross_entropy(out_batch, target_batch)
    if iteration > 0:
        res_mlp.zero_grad()
        loss.backward()
        optimizer.step()
    if iteration == 2 ** iteration.bit_length() - 1:
        pred_batch = out_batch.max(1)[1]
        accuracy = (pred_batch == target_batch).float().sum() / len(in_batch)
        print(f'Iteration {iteration} accuracy: {accuracy}')
        visualize_net(res_mlp, classify_target)

#other module tricks
# nn.Parameter: wraps a tensor so it counts as trainable.
# .train() / .eval(): some layers behave differently in training vs inference (Dropout, BatchNorm).
# Buffers: values learned WITHOUT the optimizer, e.g. BatchNorm's running mean/variance.
# Predefined models exist:
import torchvision
resnet = torchvision.models.resnet18(num_classes=100)   # ResNet-18 for 100-way image classification

# Quick Dropout demo:
drop = torch.nn.Dropout(0.5)
x = torch.ones(8)
drop.train(); print(drop(x))   # random zeros, survivors doubled
drop.eval();  print(drop(x))   # unchanged (all kept)


# Dataset = stores samples + labels, gives ONE at a time.
# DataLoader = wraps a Dataset and gives MINIBATCHES (can shuffle and load in parallel).
# Keeping them separate keeps data code tidy.
#loading a dataset 
# FashionMNIST: 60,000 training + 10,000 test images, each 28x28 grayscale clothing, 10 classes.
# root = where data is stored, train = training or test set, download = fetch if missing,
# transform=ToTensor() converts images to tensors (needs internet on first run).
import torch
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt


training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

#iterating and visualising the dataset 
# A Dataset can be indexed like a list: training_data[i] gives (image, label).
# labels_map turns the number into a name. This grid shows 9 random images.
# img.squeeze() removes the size-1 channel dim: (1,28,28) -> (28,28), needed for plotting.

labels_map = {
    0: "T-Shirt",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot",
}
figure = plt.figure(figsize=(8, 8))
cols, rows = 3, 3
for i in range(1, cols * rows + 1):
    sample_idx = torch.randint(len(training_data), size=(1,)).item()
    img, label = training_data[sample_idx]
    figure.add_subplot(rows, cols, i)
    plt.title(labels_map[label])
    plt.axis("off")
    plt.imshow(img.squeeze(), cmap="gray")
plt.show()

#creating a custom dataset for your files 
# A custom Dataset needs 3 methods:
#   __init__    runs once: loads the labels CSV, stores image folder + transforms
#   __len__     returns the number of samples
#   __getitem__ loads image number idx, gets its label, applies transforms, returns (image, label)
# labels.csv looks like:  tshirt1.jpg, 0
# This is a template. It needs your own images + CSV to actually run, so just defining the class is fine.

import os
import pandas as pd
from torchvision.io import read_image

class CustomImageDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = read_image(img_path)
        label = self.img_labels.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label
    
#preparing your data for training with dataloaders 
# batch_size=64 -> 64 samples per batch. shuffle=True reshuffles after every full pass (reduces overfitting).

from torch.utils.data import DataLoader

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)

# Display image and label.
# Expected output: features [64, 1, 28, 28] (batch, channel, height, width), labels [64].
# break stops after the first batch, since we only want a peek.
for train_features, train_labels in train_dataloader:
  print(f"Feature batch shape: {train_features.size()}")
  print(f"Labels batch shape: {train_labels.size()}")
  img = train_features[0].squeeze()
  label = train_labels[0]
  plt.imshow(img, cmap="gray")
  plt.show()
  print(f"Label: {label}")
  break

