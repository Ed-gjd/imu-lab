# -*- coding: utf-8 -*-
"""Mahony 互补滤波（6轴，无磁）姿态收敛演示。
真值：静止，roll=20deg, pitch=-10deg, yaw=0；陀螺常零偏 [0.5,-0.3,0.2] deg/s + 白噪声；加计白噪声。
从 q=[1,0,0,0]（水平、yaw=0）起步，200 Hz，看 roll/pitch 误差、零偏估计、yaw 漂移。
"""
import numpy as np
D2R=np.pi/180
def qmul(a,b):
    w1,x1,y1,z1=a; w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2,
                     w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2,
                     w1*z2+x1*y2-y1*x2+z1*w2])
def qnorm(q): return q/np.linalg.norm(q)
def rotmat(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def euler_from_q(q):
    w,x,y,z=q
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    return np.array([roll,pitch,yaw])/D2R
def q_from_euler(r,p,y):
    r,p,y=r*D2R,p*D2R,y*D2R
    cr,sr=np.cos(r/2),np.sin(r/2); cp,sp=np.cos(p/2),np.sin(p/2); cy,sy=np.cos(y/2),np.sin(y/2)
    return np.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])

def run(kp=0.5, ki=0.05, dt=0.005, T=60.0, gyro_noise=0.014, acc_noise_ug=190.0, seed=7, print_series=False):
    rng=np.random.default_rng(seed)
    q_true=q_from_euler(20,-10,0); R_true=rotmat(q_true)
    g_body=R_true.T@np.array([0,0,1.0])      # 归一化重力方向(body)
    bias_true=np.array([0.5,-0.3,0.2])*D2R   # rad/s
    NG=gyro_noise*D2R; NA=acc_noise_ug*1e-6   # accel noise density in g/sqrtHz
    q=q_from_euler(0,0,0); b_hat=np.zeros(3)
    nt=int(T/dt); ts=[]; errs=[]; bhats=[]; yaws=[]
    for k in range(nt):
        t=k*dt
        w_meas=bias_true + rng.normal(0,NG/np.sqrt(dt),3)
        # accel: 归一化 g 方向 + noise (g)
        a_meas=g_body + rng.normal(0,NA/np.sqrt(dt),3); a_meas/=np.linalg.norm(a_meas)
        R=rotmat(q)
        v=R.T@np.array([0,0,1.0])
        e=np.cross(a_meas,v)
        b_hat += ki*e*dt
        w_corr=w_meas + kp*e + b_hat   # 注意: 测量含 +bias, 估计的修正项 b_hat 应取负; 这里用 b_hat 存 -bias
        q=q+0.5*dt*qmul(q,np.array([0.0,*w_corr])); q=qnorm(q)
        if k%20==0 or k==nt-1:
            eu_true=euler_from_q(q_true); eu=euler_from_q(q)
            errs.append(np.linalg.norm(eu[:2]-eu_true[:2])); yaws.append(eu[2]-eu_true[2]); ts.append(t); bhats.append((-b_hat/D2R).copy())
    return np.array(ts),np.array(errs),np.array(yaws),np.array(bhats)

if __name__=="__main__":
    ts,errs,yaws,bhats=run()
    print("Mahony 6轴 (kp=0.5, ki=0.05), 200Hz, 真值 roll=20deg pitch=-10deg, gyro bias=[0.5,-0.3,0.2]deg/s")
    print(f"{'t(s)':>6} | {'roll/pitch误差(deg)':>18} | {'yaw漂移(deg)':>11} | {'bias估计 x/y/z (deg/s)':>26}")
    for t in [0.05,0.2,0.5,1,2,5,10,20,30,60]:
        i=np.argmin(abs(ts-t))
        print(f"{ts[i]:>6.2f} | {errs[i]:>18.4f} | {yaws[i]:>11.3f} | {bhats[i,0]:>8.4f} {bhats[i,1]:>8.4f} {bhats[i,2]:>8.4f}")
    for th in [5,1,0.1]:
        idx=np.where(errs<th)[0]
        print(f"roll/pitch 误差首次 < {th} deg 的时间: {ts[idx[0]] if len(idx) else None} s")
    print("注：6轴 AHRS 的 yaw 不可观（无航向基准），z 轴零偏 0.2deg/s 会让 yaw 持续漂：60s≈12deg。")
