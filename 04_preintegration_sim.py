# -*- coding: utf-8 -*-
"""IMU 预积分 (Forster 2015) 小仿真：2D 平面、匀速转弯 v=1 m/s, yaw rate=0.2 rad/s。
IMU 参数用 BMI088: 陀螺噪声密度 0.014 deg/s/sqrt(Hz), 加计 190 ug/sqrt(Hz),
残余零偏: 陀螺 2 deg/h, 加计 1 mg。200 Hz 采样, 1 s 关键帧间隔。
对比: 真值 Δp/Δv/Δθ vs (a) 含零偏预积分 (b) 用真零偏扣掉后的预积分 (c) 无零偏只有噪声。
"""
import numpy as np
D2R=np.pi/180
G=9.80665
DT=1/200.0
W=0.2           # yaw rate rad/s
V=1.0           # forward speed m/s
T=5.0
rng=np.random.default_rng(11)

# 真值：世界系 x-y，初始 yaw=0
nt=int(T/DT); tt=(np.arange(nt)+1)*DT
yaw=W*tt                               # 真值 yaw
x=V/W*np.sin(W*tt); y=V/W*(1-np.cos(W*tt))  # 圆弧
# 体坐标系下真值：specific force = [0, V*W]（向心加速度沿 body y）
f_body_true=np.array([0.0, V*W])
w_true=W

# 噪声参数
NG=0.014*D2R                          # rad/s/sqrt(Hz)
NA=190e-6*G                           # m/s^2/sqrt(Hz)
bg_true=2.0*D2R/3600                  # rad/s  (2 deg/h)
ba_true=1e-3*G                        # m/s^2  (1 mg)

def preintegrate(nsteps, use_bias=True, add_noise=True, seed=0):
    rng=np.random.default_rng(seed)
    th=0.0; dv=np.zeros(2); dp=np.zeros(2); vv=np.zeros(2)
    for k in range(nsteps):
        w=w_true + (bg_true if use_bias else 0.0)
        a=f_body_true + (np.array([ba_true,0.0]) if use_bias else 0.0)
        if add_noise:
            w += rng.normal(0, NG/np.sqrt(DT))
            a += rng.normal(0, NA/np.sqrt(DT), 2)
        w -= bg_true if (use_bias and False) else 0.0
        # 用当前 th 的旋转 matrix R(th) body->keyframe帧
        R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
        dp += vv*DT + 0.5*(R@a)*DT*DT
        vv += (R@a)*DT
        th += w*DT
    return th, vv, dp

def truth_window(t0,t1):
    # 在关键帧 i (t0) 的机体系下的真值变化: ΔR=R(t0)^T R(t1) => Δθ=W*(t1-t0)
    # Δp_body_i = R(t0)^T (p(t1)-p(t0)), Δv_body_i = R(t0)^T (v(t1)-v(t0))
    def pos(t): return np.array([V/W*np.sin(W*t), V/W*(1-np.cos(W*t))])
    def vel(t): return np.array([V*np.cos(W*t), V*np.sin(W*t)])
    R0=np.array([[np.cos(W*t0),-np.sin(W*t0)],[np.sin(W*t0),np.cos(W*t0)]])
    dth=W*(t1-t0); dv=R0.T@(vel(t1)-vel(t0)); dp=R0.T@(pos(t1)-pos(t0)-(t1-t0)*vel(t0))
    return dth,dv,dp

print("="*84)
print("A. 1 秒关键帧间隔内的预积分误差 (BMI088 噪声 + 残余零偏 2deg/h & 1mg), 200 Hz, 2000 次蒙特卡洛")
print("="*84)
n1=int(1.0/DT)
true=truth_window(0.0,1.0)
for label,kw in [("噪声+零偏(不扣零偏)",dict(use_bias=True,add_noise=True)),
                 ("仅噪声(零偏已标掉)",dict(use_bias=False,add_noise=True)),
                 ("仅零偏(无噪声)",dict(use_bias=True,add_noise=False))]:
    errs=[]
    for s in range(2000):
        th,dv,dp=preintegrate(n1,seed=s,**kw)
        errs.append([abs(th-true[0]), np.linalg.norm(dp-true[2]), np.linalg.norm(dv-true[1])])
    e=np.array(errs)
    print(f"{label:22s}: Δθ误差 mean={e[:,0].mean()/D2R:.4f}deg | Δp误差 mean={e[:,1].mean()*1000:.2f} mm  p95={np.percentile(e[:,1],95)*1000:.2f} mm | Δv误差 mean={e[:,2].mean()*1000:.2f} mm/s")

print("\nB. 连续 5 秒靠预积分递推(无任何外部观测)的累计位置误差：")
for label,kw in [("噪声+零偏(不扣)",dict(use_bias=True,add_noise=True)),
                 ("仅噪声",dict(use_bias=False,add_noise=True)),
                 ("仅零偏",dict(use_bias=True,add_noise=False))]:
    pos_err=[]
    for s in range(500):
        rng2=np.random.default_rng(s)
        th=0.0; vv=np.zeros(2); dp=np.zeros(2)
        for k in range(int(5.0/DT)):
            w=w_true+(bg_true if kw['use_bias'] else 0)+ (rng2.normal(0,NG/np.sqrt(DT)) if kw['add_noise'] else 0)
            a=f_body_true+np.array([ba_true,0.0])*(1 if kw['use_bias'] else 0)+(rng2.normal(0,NA/np.sqrt(DT),2) if kw['add_noise'] else 0)
            R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
            dp+=vv*DT+0.5*(R@a)*DT*DT; vv+=(R@a)*DT; th+=w*DT
        true_p=np.array([V/W*np.sin(W*5), V/W*(1-np.cos(W*5))])-np.array([V*5,0.0])
        pos_err.append(np.linalg.norm(dp-true_p))
    pos_err=np.array(pos_err)
    print(f"{label:16s}: 5 s 末位置误差 均值={pos_err.mean():.3f} m, 中位={np.median(pos_err):.3f} m, p95={np.percentile(pos_err,95):.3f} m")
print("\n公式(Forster 2015): ΔR_ij=∏Exp((ω_k-b_g)Δt); Δv_ij=Σ ΔR_k(a_k-b_a)Δt; Δp_ij=Σ(Δv_k Δt + ½ ΔR_k(a_k-b_a)Δt²)")
print("要点: 零偏在预积分里先当常量, 优化时用一阶雅可比 Δp(b+δb)≈Δp+J δb 修正, 不必重积分。")
