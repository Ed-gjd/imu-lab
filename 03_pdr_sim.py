# -*- coding: utf-8 -*-
"""手机 PDR 误差仿真：步长误差 + 航向误差 → 位置漂移；以及地图/UWB 纠正后的效果。
模型: 每步 k: p_{k+1} = p_k + s_k * [cos(theta_k), sin(theta_k)]
  s_k = L0*(1+eps_sys) + N(0, L0*sigma_s)
  theta_k = theta0 + b_theta + N(0, sigma_theta) 累积随机游走(陀螺积分/磁扰)
"""
import numpy as np
D2R=np.pi/180

def run(L_total=200.0, L0=0.70, eps_sys=0.0, sigma_s=0.03, b_deg=2.0, sigma_th_deg=1.0,
        uwb_every_m=None, uwb_sigma=0.2, map_corridor=False, nrun=2000, seed=3):
    rng=np.random.default_rng(seed)
    N=int(round(L_total/L0))
    finals=[]; steps_max=[]
    for r in range(nrun):
        x=y=0.0; th=90*D2R  # 沿 +y 北走
        next_uwb = uwb_every_m if uwb_every_m else None
        maxdev=0.0
        for k in range(N):
            s=L0*(1+eps_sys)+rng.normal(0,L0*sigma_s)
            th += b_deg*D2R*0 + rng.normal(0,sigma_th_deg*D2R)  # 随机游走
            th_true=90*D2R + b_deg*D2R  # 系统航向偏差
            heading = th + (b_deg*D2R)
            x += s*np.cos(heading); y += s*np.sin(heading)
            if map_corridor:
                x = 0.0                      # 走廊约束：横向拉回中线
            if next_uwb is not None and (k+1)*L0 >= next_uwb:
                x = rng.normal(0, uwb_sigma); y = (k+1)*L0 + rng.normal(0, uwb_sigma)
                next_uwb += uwb_every_m
            maxdev=max(maxdev,(y-(k+1)*L0*1.0)**2+x**2)**0.5
        finals.append((x, y - N*L0, np.hypot(x, y - N*L0))); steps_max.append(maxdev)
    f=np.array(finals)
    return N, f[:,2], f[:,0], f[:,1]

if __name__=="__main__":
    print("="*80); print("A. 系统误差为主的确定性估算 (200 m 行程, 步长 0.70 m)")
    print(f"{'步长系统误差':>12} | {'航向系统偏差':>12} | {'纵向误差(m)':>11} {'横向误差(m)':>11} {'合计(m)':>9} {'占行程%':>7}")
    for eps,bt in [(0.02,0),(0.05,0),(0,1),(0,2),(0,5),(0.02,1),(0.02,2),(0.03,3),(0.05,5)]:
        lon=200*eps; lat=200*np.sin(bt*D2R); tot=np.hypot(lon,lat)
        print(f"{eps*100:>11.1f}% | {bt:>10.1f}° | {lon:>11.2f} {lat:>11.2f} {tot:>9.2f} {tot/200*100:>6.2f}%")
    print("\n" + "="*80); print("B. 蒙特卡洛 (2000 次): 200 m, 步长随机误差 sigma=3%, 航向随机游走 1°/步, 航向系统偏差 2°")
    N,d,dx,dy=run()
    print(f"步数={N} | 误差均值={d.mean():.2f} m | 中位={np.median(d):.2f} m | p95={np.percentile(d,95):.2f} m | 占行程: 均值 {d.mean()/200*100:.2f}%  p95 {np.percentile(d,95)/200*100:.2f}%")
    print(f"  纵向(沿行进)均值={np.mean(np.abs(dy)):.2f} m, 横向均值={np.mean(np.abs(dx)):.2f} m (横向由航向误差主导)")
    print("\nC. 同样条件加外部纠正 (航向系统偏差 2°, 随机 1°/步, 步长随机 3%):")
    for name,kw in [("纯 PDR",{}),
                    ("UWB 每 20 m (sigma 0.2 m)",dict(uwb_every_m=20.0,uwb_sigma=0.2)),
                    ("UWB 每 10 m (sigma 0.2 m)",dict(uwb_every_m=10.0,uwb_sigma=0.2)),
                    ("地图走廊约束(横向归零)",dict(map_corridor=True)),
                    ("地图 + UWB 每 20 m",dict(map_corridor=True,uwb_every_m=20.0,uwb_sigma=0.2)),
                    ("地图 + UWB 每 20 m + 步长系统误差2%",dict(map_corridor=True,uwb_every_m=20.0,uwb_sigma=0.2,eps_sys=0.02))]:
        N,d,dx,dy=run(**kw)
        print(f"  {name:34s}: 均值={d.mean():7.2f} m  中位={np.median(d):7.2f} m  p95={np.percentile(d,95):7.2f} m  ({d.mean()/200*100:5.2f}% 行程)")
    print("\nD. 不同行程长度下的 1%/2%/5% 绝对误差 (m):")
    print(f"{'行程(m)':>8} | {'1%':>6} {'2%':>6} {'5%':>6}")
    for L in [50,100,200,500,1000]:
        print(f"{L:>8} | {L*0.01:>6.1f} {L*0.02:>6.1f} {L*0.05:>6.1f}")
    print("\nE. 要达到 <1% 行程: 航向误差与步长误差的允许组合 (200 m, 忽略地图修正, 合成误差=1%):")
    for bt in [0.1,0.2,0.5,1.0]:
        lat=200*np.sin(bt*D2R); allow=np.sqrt(max((2.0**2-lat**2),0))/200*100
        print(f"  航向系统偏差 {bt:>4.1f}° → 横向 {lat:5.2f} m → 剩余给步长系统误差的预算 {allow:4.2f}%")
