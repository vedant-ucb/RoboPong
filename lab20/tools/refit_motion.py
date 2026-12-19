import numpy as np,pandas as pd,json
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Reproduce the offline monocular fit; does not command a robot')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
P=Path(__file__).resolve().parents[1]/'src/ur7e_throw/data';obs=pd.read_csv(P/'tossingbot_landmarks.csv');uv=obs.iloc[:,1:].values.reshape(-1,4,2);N=len(uv)
def mat(p,r):
 m=np.eye(4);m[:3,:3]=R.from_euler('xyz',r).as_matrix();m[:3,3]=p;return m
orig=[mat(*x) for x in [([0,0,.1625],[0,0,0]),([0,0,0],[np.pi/2,0,0]),([-.425,0,0],[0,0,0]),([-.3922,0,.1333],[0,0,0]),([0,-.0997,0],[np.pi/2,0,0]),([0,.0996,0],[np.pi/2,np.pi,np.pi])]]
tool=mat([0,0,0],[0,-np.pi/2,-np.pi/2])@mat([0,0,0],[np.pi/2,0,np.pi/2])
def fk(Q):
 q=np.zeros((N,6));q[:,1:4]=Q;q[:,4]=-np.pi/2;q[:,5]=np.pi
 m=np.broadcast_to(mat([0,0,0],[0,0,np.pi]),(N,4,4)).copy();pts=[]
 for j in range(6):
  rz=np.broadcast_to(np.eye(4),(N,4,4)).copy();c=np.cos(q[:,j]);s=np.sin(q[:,j]);rz[:,0,0]=c;rz[:,0,1]=-s;rz[:,1,0]=s;rz[:,1,1]=c;m=m@orig[j]@rz
  if j in [1,2,3]:pts.append(m[:,:3,3].copy())
 t=m@tool;pts.append((t@np.array([0,0,.2,1]))[:,:3]);return np.stack(pts,axis=1)
def project(par,points):return np.exp(par[3])*(points@R.from_rotvec(par[:3]).as_matrix().T)[...,:2]+par[4:6]
A=np.arctan2(-(uv[:,1,1]-uv[:,0,1]),-(uv[:,1,0]-uv[:,0,0]));B=np.arctan2(-(uv[:,2,1]-uv[:,1,1]),-(uv[:,2,0]-uv[:,1,0]));initq=np.c_[-A,A-B,np.full(N,-2.)]
# Fit alternating frames; evaluate interleaved frames with spline interpolation.
train=np.arange(N)%2==0;train[-1]=True
ids=np.where(train)[0]
def unpack(x):return CubicSpline(ids,x[6:].reshape(-1,3),axis=0)(np.arange(N))
def residual(x):
 q=unpack(x);pred=project(x[:6],fk(q));weights=np.array([1,1,1,.55])[None,:,None]
 return np.r_[((pred[train]-uv[train])*weights).ravel(),(.65*np.diff(q,n=2,axis=0)).ravel(),(.12*(q-initq)).ravel()]
best=None
for roll in [0,.2,-.2]:
 cam=np.r_[R.from_matrix(np.array([[-1,0,0],[0,0,-1],[0,-1,0]])).as_rotvec(),np.log(120),260,100];cam[0]+=roll
 x=np.r_[cam,initq[train].ravel()];r=least_squares(residual,x,max_nfev=250)
 if best is None or np.sum(r.fun**2)<np.sum(best.fun**2):best=r
q=unpack(best.x);pred=project(best.x[:6],fk(q));out={'frames':obs.frame.tolist(),'q':[[0,*a,-np.pi/2,np.pi] for a in q.tolist()],'camera':best.x[:6].tolist(),'observed':uv.tolist(),'projected':pred.tolist(),'train_frames':obs.frame[train].tolist(),'validation_frames':obs.frame[~train].tolist()}
for subset,name in [(train,'train'),(~train,'validation')]:
 err=np.linalg.norm(pred[subset]-uv[subset],axis=2);out[name+'_joint_rmse_px']=float(np.sqrt(np.mean(err[:,:3]**2)));out[name+'_tcp_rmse_px']=float(np.sqrt(np.mean(err[:,3]**2)))
args.output.write_text(json.dumps(out));print({k:v for k,v in out.items() if 'rmse' in k});print('q range',np.degrees(np.ptp(q,axis=0)));print('release',np.degrees(q[13:15]));
