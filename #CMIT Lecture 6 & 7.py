#CMIT Lecture 6 & 7

#Task 1: Generate 𝑆1,…,𝑆10∼([0,1]2)independently.
import torch
import matplotlib.pyplot as plt

#torch.rand gives numbers uniform in [0,1) 
S1 = torch.rand(10, 2)   # 10 points, each (x, y) uniform in [0,1]^2
print(S1)

#Task 2: For 𝑛=256, generate a discrete 𝑛×𝑛 image 𝐼 of the Voronoi tessellation with seeds 𝑆1,…,𝑆10. For 𝑥,𝑦∈0,…,𝑛−1, let 𝑝𝑥,𝑦=(𝑥𝑛,𝑦𝑛) Set 𝐼(𝑥,𝑦)=𝑗 if 𝑝𝑥,𝑦 lies in the 𝑗-th Voronoi cell.
def voronoi_image(S, n=256):
    coords = torch.arange(n) / n                              # 0, 1/n, ..., (n-1)/n
    px, py = torch.meshgrid(coords, coords, indexing='ij')    # px[x,y] = x/n, py[x,y] = y/n
    P = torch.stack([px, py], dim=-1)                         # shape (n, n, 2): the point p_{x,y}
    # Broadcasting: (n,n,1,2) - (1,1,k,2) -> (n,n,k,2), the difference to every seed
    dist = (P[:, :, None, :] - S[None, None, :, :]).norm(dim=-1)   # shape (n, n, k)
    return dist.argmin(dim=-1)                                # index of the nearest seed, shape (n, n)

n = 256
I1 = voronoi_image(S1, n)

plt.imshow(I1.T, origin='lower', extent=[0, 1, 0, 1], cmap='tab10')
plt.scatter(S1[:, 0], S1[:, 1], c='black', s=20)              # show the seeds
plt.title('Voronoi tessellation, 10 seeds')
plt.show()
#Because the pixels still sit at (x/n, y/n), the image only covers [0,1]², but the seeds are spread over the bigger square [−1,2]². So you'll see only a small window of the picture, and many of the 90 seeds fall outside it. Their cells can still show up at the edges if they're the closest seed to some pixel. That follows the task as written.
#argmin counts from 0, so the cells are labelled 0 to 9. For 1 to 10, use I1 = voronoi_image(S1, n) + 1
#I1.T with origin='lower' is only for plotting, so x runs left to right and y runs bottom to top.

#Task 3: 90 seeds in [−1,2]²
#Because the pixels still sit at (x/n, y/n), the image only covers [0,1]², but the seeds are spread over the bigger square [−1,2]². So you'll see only a small window of the picture, and many of the 90 seeds fall outside it. Their cells can still show up at the edges if they're the closest seed to some pixel. That follows the task as written.

S3 = torch.rand(90, 2) * 3 - 1      # uniform in [0,1] -> stretch to width 3 -> shift to [-1,2]
print(S3.min(), S3.max())           # quick check: should be between -1 and 2

I3 = voronoi_image(S3, 256)

plt.imshow(I3.T, origin='lower', extent=[0, 1, 0, 1], cmap='nipy_spectral')
plt.scatter(S3[:, 0], S3[:, 1], c='black', s=10)
plt.xlim(0, 1); plt.ylim(0, 1)
plt.title('Voronoi tessellation, 90 seeds')
plt.show()

coords = -1 + 3 * torch.arange(256) / 256

