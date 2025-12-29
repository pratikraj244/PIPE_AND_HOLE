import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection import FasterRCNN
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as F
import matplotlib.pyplot as plt
from PIL import Image
class CocoTrans:
  def __call__(self,image,target):
    image = F.to_tensor(image)  # converts image to tensor
    return image,target
def coco_dataset(img,ann):
  return CocoDetection(img,ann,transforms=CocoTrans())
train_data = coco_dataset(
    img = "/content/sample_images2", # this is a image folder containing multiple input images
    ann = "/content/annotation6_coco.json" # this is a json file where holes in pipe cutouts of the input images are annotated
)
val_data = coco_dataset(
    img = "/content/sample_images2",
    ann = "/content/annotation6_coco.json"
)
"""takes one image at a time, and for collate_fn, it means we collect all images and targets one by one, zip them all and store them in two single tuples
x will look like: x = [(image1,image2,image3....),(target1,target2,target3.....)] where 1st tuple is images tensor, and 2nd tuple is target tensor"""

train_load = DataLoader(train_data,batch_size=1,shuffle=True,collate_fn=lambda x: tuple(zip(*x)))
valid_load = DataLoader(val_data,batch_size=1,shuffle=True,collate_fn=lambda x: tuple(zip(*x)))
def get_model(num_class):
  model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True) # import rcnn models
  feature = model.roi_heads.box_predictor.cls_score.in_features # it takes the features of the images
  model.roi_heads.box_predictor = FastRCNNPredictor(feature,num_class) # this code helps to predict, where the bounding box should be marked around, also it takes feature of the image as well as class
  return model
num_classes = 3 # Increased num_classes to account for labels up to 2 (1 for background + 2 for objects) # for this case classes that I annotated were pipe and holes
model = get_model(num_classes)
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device) # use gpu, and if does not support use cpu to run the code
param = [p for p in model.parameters() if p.requires_grad] # a list of weights and biases or other parameters that needs to be changed
opt = torch.optim.SGD(param,lr=0.005,momentum=0.9,weight_decay=0.0005) # a stochiastic gradient descent optimizer, that adjusts weights and biases based on loss or gradients
# lr = learning rate, momentum means to speed up to ignore small fluctuations in loss function, weight_decay means penalizes larger weights to avoid overfitting
lr_scheduler = torch.optim.lr_scheduler.StepLR(opt,step_size=3,gamma=0.1)
def train_one(model,optimizer,data_loader,device,epoch):
  model.train()
  for images, targets in data_loader:
    images = [im.to(device) for im in images] # moves image data to gpu or cpu for faster computation
    processed_targets_batch = [] # This is an array that we will append the bbox and labels
    valid_images_batch = [] # this array will append the input images

    for i,target in enumerate(targets):
      boxes = [] # this will append the bbox
      labels =[] # this will append the categories
      for obj in target:
        bbox = obj["bbox"]
        x,y,w,h = bbox # x = x-intercept, y = y-intercept, w = width of bbox, h = height of bbox
        if w > 0 and h > 0:
          boxes.append([x,y,x+w,y+h]) # this will form a bbox
          labels.append(obj["category_id"]) # this will take the category id

      if boxes:
        # Create a dictionary for the current image's targets
        current_image_targets = {
            "boxes":torch.tensor(boxes,dtype=torch.float32).to(device), # boxes and labels are converted to tensor
            "labels":torch.tensor(labels,dtype=torch.int64).to(device),
        }
        processed_targets_batch.append(current_image_targets)
        valid_images_batch.append(images[i])

    if not processed_targets_batch: # or else continue to next iteration
        continue

    images = valid_images_batch # input images
    loss_dict = model(images,processed_targets_batch) # input images and (bbox and labels)
    losses = sum(loss for loss in loss_dict.values()) # calculating sum of losses
    opt.zero_grad() # forward propogation
    losses.backward() # backward propogation
    opt.step()
  print(f"Epoch: {epoch}, Loss: {losses}")
  num_epoch = 5
for ep in range(num_epoch):
  train_one(model,opt,train_load,device,ep)
  lr_scheduler.step() # calculation of loss, per epoch

# 1st image
def prep_image(img_path):
  image_pil = Image.open(img_path).convert("RGB")
  image_tensor = F.to_tensor(image_pil) # Convert to tensor
  return image_pil, image_tensor # Return both the PIL image and the tensor
img_path = "/content/sample25.png" # this is the test image path
# Get both the PIL image for display and the tensor for the model
image_pil_for_display, image_tensor_for_model = prep_image(img_path)
model.eval() # Set the model to evaluation mode
with torch.no_grad():
  # Pass a list containing the tensor to the model, and move it to the correct device
  pred = model([image_tensor_for_model.to(device)])
coco_class = {0:"background",1:"pipe",2:"hole"}
def get_class_name(class_id):
  return coco_class.get(class_id,"unknown")
def draw_circle(image,pred,figsize=(10,10)):
  boxes = pred[0]["boxes"].cpu().numpy()
  labels = pred[0]["labels"].cpu().numpy()
  scores = pred[0]["scores"].cpu().numpy()
  threshold = 0.5
  plt.figure(figsize=figsize)
  plt.imshow(image) # This now correctly uses the PIL image
  ax = plt.gca()
  for box,label,score in zip(boxes,labels,scores):
    if score > threshold:
      x_min,y_min,x_max,y_max = box
      class_name = get_class_name(label)
      # Drawing a circle based on bbox, centered (assuming approximate circle fitting the bounding box)
      # For precise bounding box, plt.Rectangle would be more appropriate.
      # Corrected: plt.Rectangle expects (x, y), width, height
      width = x_max - x_min
      height = y_max - y_min
      x_centre = (x_min + x_max)/2
      y_centre = (y_min + y_max)/2
      ax.add_patch(plt.Rectangle((x_min, y_min), width, height, linewidth=2, edgecolor = "r", facecolor="none"))
      plt.text(x_min, y_min, f"{class_name}: {score:.2f}", color="white", bbox=dict(facecolor='red', alpha=0.5)) # Added bbox for visibility
      plt.text(x_centre, y_centre, f"({x_centre:.2f}, {y_centre:.2f})")
      print([x_centre,y_centre])
  plt.show()
# Pass the PIL image for display
draw_circle(image_pil_for_display,pred,figsize=(10,10))

# 2nd image
def prep_image(img_path):
  image_pil = Image.open(img_path).convert("RGB")
  image_tensor = F.to_tensor(image_pil) # Convert to tensor
  return image_pil, image_tensor # Return both the PIL image and the tensor
img_path = "/content/sample26-min.png"
# Get both the PIL image for display and the tensor for the model
image_pil_for_display, image_tensor_for_model = prep_image(img_path)
model.eval() # Set the model to evaluation mode
with torch.no_grad():
  # Pass a list containing the tensor to the model, and move it to the correct device
  pred = model([image_tensor_for_model.to(device)])
coco_class = {0:"background",1:"pipe",2:"hole"}
def get_class_name(class_id):
  return coco_class.get(class_id,"unknown")
def draw_circle(image,pred,figsize=(10,10)):
  boxes = pred[0]["boxes"].cpu().numpy()
  labels = pred[0]["labels"].cpu().numpy()
  scores = pred[0]["scores"].cpu().numpy()
  threshold = 0.5
  plt.figure(figsize=figsize)
  plt.imshow(image) # This now correctly uses the PIL image
  ax = plt.gca()
  for box,label,score in zip(boxes,labels,scores):
    if score > threshold:
      x_min,y_min,x_max,y_max = box
      class_name = get_class_name(label)
      # Drawing a circle based on bbox, centered (assuming approximate circle fitting the bounding box)
      # For precise bounding box, plt.Rectangle would be more appropriate.
      # Corrected: plt.Rectangle expects (x, y), width, height
      width = x_max - x_min
      height = y_max - y_min
      x_centre = (x_min + x_max)/2
      y_centre = (y_min + y_max)/2
      ax.add_patch(plt.Rectangle((x_min, y_min), width, height, linewidth=2, edgecolor = "r", facecolor="none"))
      plt.text(x_min, y_min, f"{class_name}: {score:.2f}", color="white", bbox=dict(facecolor='red', alpha=0.5)) # Added bbox for visibility
      plt.text(x_centre, y_centre, f"({x_centre:.2f}, {y_centre:.2f})")
      print([x_centre,y_centre])
  plt.show()
# Pass the PIL image for display
draw_circle(image_pil_for_display,pred,figsize=(10,10))

# same for rest of the images, we will get the holes marked with high accuracy
