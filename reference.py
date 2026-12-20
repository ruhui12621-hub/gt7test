"""Final observed tuning from lap 1, with logging and hot reload removed."""
import cv2

def control(a,gas,e):
    old=e
    e=.5*e+.5*a if a is not None else e*.78
    steer = e*85 + max(-2200,min(2200,(e-old)*130))
    throttle = gas if a is not None and abs(e)<110 else min(gas,145)
    return int(max(-27000,min(27000,steer))),throttle,e

def aim(im):
 b,g,r=cv2.split(im[265:361,80:880])
 m=cv2.inRange(cv2.subtract(g,b),15,125)&cv2.inRange(cv2.subtract(r,b),15,125)&cv2.inRange(cv2.absdiff(r,g),0,12)
 pts=[]
 for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
  x,y,w,h=cv2.boundingRect(c)
  x+=w/2-400;y+=h/2+265
  if 4<=w<=85 and 2<=h<=32 and .24*(y-277)<w<1.18*(y-254) and w>=h and cv2.contourArea(c)>.25*w*h:
   l=int(x+400-w*.72);u=int(x+400+w*.72);j=int(y-265)
   if l>0 and u<800 and int(g[j,l])-int(b[j,l])<10 and int(g[j,u])-int(b[j,u])<10:pts.append((x,y,w))
 if not pts:return None
 return min(pts,key=lambda p:abs(p[1]-291)+abs(p[0])*.045+abs(p[2]-(p[1]-270)*.58)*.55)[0]
