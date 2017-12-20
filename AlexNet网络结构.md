<div align = "center">

## AlexNet
</div>
本文讲按照论文的章节顺序来一一展开.
### 一.介绍
AlexNet[1]是一种卷积神经网络,最初是用CUDA编写的,在GPU支持下运行,在2012年的ILSVRC比赛中大放异彩,以领先第二名10.8个百分点的top-5 error夺得冠军,达到了15.3%的成绩.网络的设计者是Alex Krizhevsky,AlexNet因此而得名.
### 二.网络结构

![图1](http://upload-images.jianshu.io/upload_images/8798237-f4c1226b42644ff0.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)
_包含五个卷积层,三个全连接层,在每一个卷积层包含了激励函数ReLU以及局部响应归一化LRN,然后在降采样处理._

### 三.网络架构中新颖的特征
#### 3.1 ReLU
之前神经网络的神经元输出都是用以下两个函数
![](https://latex.codecogs.com/png.latex?f%28x%29%20%3D%20tanh%28x%29)或者
![](https://latex.codecogs.com/png.latex?%5Cinline%20f%28x%29%20%3D%20%5Cfrac%7B1%7D%7B1&plus;e%5E%7B-x%7D%7D),他们提出了一种新的非线性激活函数![](https://latex.codecogs.com/png.latex?%5Cinline%20f%28x%29%20%3D%20max%280%2Cx%29),在训练阶段梯度下降时,后者比前两者快的多.如下图所示:  

<div  align="center"> 

![](http://upload-images.jianshu.io/upload_images/8798237-06c8b2b5d94aa05b.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)  
</div>

 _实线表示的是一个采用ReLUs结构的四层CNN,在CIFAR-10数据集上训练误差到25%,比虚线表示的采用tanh的神经网络快了约六倍._  

#### 3.2 在多个GPU上训练
单个GPU存储空间有限,使用两块GPU,在每个GPU上存储一半的kernels,这两块GPU在特定层上通信
#### 3.3 Local Response Normalization(LRN)
作者说虽然引入ReLU已经取得了比较好的效果,即它不在需要对输入正则化来预防过拟合,但是他们仍然发现适当的引入一些局部归一结构对泛化有益.我们用![](https://latex.codecogs.com/png.latex?%5Cinline%20a_%7Bx%2Cy%7D%5E%7Bi%7D)来表示一个神经元采用卷积核![](https://latex.codecogs.com/png.latex?%5Cinline%20i)在位置![](https://latex.codecogs.com/png.latex?%5Cinline%20%28x%2Cy%29)处的输出值,然后经过ReLU激活,对应的归一化激活值![](https://latex.codecogs.com/png.latex?%5Cinline%20b_%7Bx%2Cy%7D%5E%7Bi%7D)通过下式计算得到:
<div align = "center">

![](https://latex.codecogs.com/png.latex?b_%7Bx%2Cy%7D%5E%7Bi%7D%20%3D%20%5Cfrac%7Ba_%7Bx%2Cy%7D%5E%7Bi%7D%7D%7B%28k&plus;%5Calpha%20%5Csum_%7Bj%3Dmax%280%2Ci-n/2%29%7D%5E%7Bmin%28N-1%2Ci&plus;n/2%29%7D%28a_%7Bx%2Cy%7D%5E%7Bi%7D%29%5E%7B2%7D%29%5E%7B%5Cbeta%20%7D%7D)
</div>

其中![](https://latex.codecogs.com/gif.latex?%5Cinline%20k%2Cn%2C%5Calpha%20%2C%5Cbeta)是超参数,作者fix在![](https://latex.codecogs.com/gif.latex?%5Cinline%20k%3D2%2Cn%3D5%2C%2C%5Calpha%3D10%5E%7B-4%7D%20%2C%5Cbeta%20%3D%200.75)取得较好的结果.

#### 3.4 重叠池化(Overlapping pooling)
池化窗口大小小于步长![](https://latex.codecogs.com/gif.latex?%5Cinline%20sizeX%3Cstride)

### 四.避免过拟合的策略

#### 4.1 数据增强
 两种方式,第一种是在256x256的图像中随机抽取224x224的patches以及这些patches的水平镜像作为网络的输入;第二种方式是修改RGBchannel的强度,这种方式在数据量不大的情况下,可以有效增加数据量,防止过拟.
#### 4.2 Dropout
研究表明大脑在分析图像的过程中真正被激活的神经元并不多，具体哪些被激活靠得就是先前的学习，和留下来的记忆。那如果没有这个dropout层，我们的CNN在判断所有的图像是相当于所有的结点都激活了，这显然与事实情况不符,因此适当的丢掉一些节点可能会更好.  
具体做法是以一定概率将隐层神经元的输出设置为0,一般设置在全连接层,这可以有效防止过拟合但是dropout会导致模型收敛需要的迭代次数翻倍.
<div align = "center">

![](http://upload-images.jianshu.io/upload_images/1689929-a2e097e00dd5098c.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/700)
</div>

### 五.具体的网络参数
``` python
Input:227*227*3
# 1st Layer: Conv (w ReLu) -> Lrn -> Pool
conv1 = conv(self.X, 11, 11, 96, 4, 4, padding='VALID', name='conv1')#(kernel_width,kernel_height,kernel_numbers,stride_x,stride_y)
norm1 = lrn(conv1, 2, 2e-05, 0.75, name='norm1')
pool1 = max_pool(norm1, 3, 3, 2, 2, padding='VALID', name='pool1')#(kernel_width,kernel_height,stride_x,stride_y)

# 2nd Layer: Conv (w ReLu)  -> Lrn -> Pool with 2 groups
conv2 = conv(pool1, 5, 5, 256, 1, 1, groups=2, name='conv2')
norm2 = lrn(conv2, 2, 2e-05, 0.75, name='norm2')
pool2 = max_pool(norm2, 3, 3, 2, 2, padding='VALID', name='pool2')

# 3rd Layer: Conv (w ReLu)
conv3 = conv(pool2, 3, 3, 384, 1, 1, name='conv3')
# 4th Layer: Conv (w ReLu) splitted into two groups
conv4 = conv(conv3, 3, 3, 384, 1, 1, groups=2, name='conv4')

# 5th Layer: Conv (w ReLu) -> Pool splitted into two groups
conv5 = conv(conv4, 3, 3, 256, 1, 1, groups=2, name='conv5')
pool5 = max_pool(conv5, 3, 3, 2, 2, padding='VALID', name='pool5')

# 6th Layer: Flatten -> FC (w ReLu) -> Dropout
flattened = tf.reshape(pool5, [-1, 6*6*256])
fc6 = fc(flattened, 6*6*256, 4096, name='fc6')
dropout6 = dropout(fc6, self.KEEP_PROB)

# 7th Layer: FC (w ReLu) -> Dropout
fc7 = fc(dropout6, 4096, 4096, name='fc7')
dropout7 = dropout(fc7, self.KEEP_PROB)

# 8th Layer: FC and return unscaled activations
self.fc8 = fc(dropout7, 4096, self.NUM_CLASSES, relu=False, name='fc8')
```

### **reference**:  
> [1.Krizhevsky, Alex, I. Sutskever, and G. E. Hinton. "ImageNet classification with deep convolutional neural networks." Communications of the Acm 60.2(2012):2012.](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf)