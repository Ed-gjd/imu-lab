# -*- coding: utf-8 -*-
"""
消费级 IMU 纯惯导漂移仿真：解析式 + 蒙特卡洛
约定:
  gyro_bias  : 常量零偏, 单位 deg/h
  ARW        : 角随机游走, 单位 deg/sqrt(h)
  accel_bias : 加计零偏, 单位 mg (1 mg = 9.80665e-3 m/s^2)
  accel_noise: 加计噪声密度, 单位 ug/sqrt(Hz)
水平静止假设：真实加速度=0，IMU 测到的水平比力误差 a_err = g*phi(t) + b_a + n_a
  phi(t)=b*t + ARW*W(t)
  v(t)=∫a_err dt; p(t)=∫v dt
解析 1-sigma:
  gyro const bias: p = g*b*t^3/6
  gyro ARW       : p = g*ARW*t^2.5/sqrt(20)
  accel bias     : p = 0.5*b_a*t^2
  accel white    : p = N_a*t^1.5/sqrt(3)
"""
import numpy as np
G = 9.80665
D2R = np.pi/180.0

def deg_h_to_rad_s(x): return x*D2R/3600.0
def arw_to_rad_sqrt_s(x): return x*D2R/np.sqrt(3600.0)   # deg/sqrt(h) -> rad/sqrt(s)
def mg_to_ms2(x): return x*1e-3*G
def ug_sqrtHz_to_ms2(x): return x*1e-6*G   # (m/s^2)/sqrt(Hz) 数值等同于 m/s^1.5

def analytic(t, gb_degh, arw_degsqrth, ab_mg, an_ug):
    b = deg_h_to_rad_s(gb_degh); N = arw_to_rad_sqrt_s(arw_degsqrth)
    ba = mg_to_ms2(ab_mg); Na = ug_sqrtHz_to_ms2(an_ug)
    p_gb = G*b*t**3/6.0
    p_arw = G*N*t**2.5/np.sqrt(20.0)
    p_ab = 0.5*ba*t**2
    p_an = Na*t**1.5/np.sqrt(3.0)
    return p_gb, p_arw, p_ab, p_an

def monte_carlo(T, dt, gb_degh, arw_degsqrth, ab_mg, an_ug, nrun=2000, seed=0):
    rng = np.random.default_rng(seed)
    nt = int(round(T/dt)); t = np.arange(nt)*dt
    b = deg_h_to_rad_s(gb_degh); N = arw_to_rad_sqrt_s(arw_degsqrth)
    ba = mg_to_ms2(ab_mg); Na = ug_sqrtHz_to_ms2(an_ug)
    # 每次运行常量零偏在 [0.5,1.5]x 上均匀（体现"标定后仍有残余"的不确定）
    gb = b*rng.uniform(0.5,1.5,(nrun,1))
    ab = ba*rng.uniform(0.5,1.5,(nrun,1))
    # 采样噪声标准差 = 密度/sqrt(dt)
    wg = rng.normal(0.0, N/np.sqrt(dt), (nrun,nt))
    wa = rng.normal(0.0, Na/np.sqrt(dt), (nrun,nt))
    phi = np.cumsum((gb + wg)*dt, axis=1)            # rad
    aerr = G*phi + ab + wa                            # m/s^2
    v = np.cumsum(aerr*dt, axis=1)
    p = np.cumsum(v*dt, axis=1)
    return t, p

if __name__ == "__main__":
    print("="*78)
    print("A. 解析漂移（1-sigma / 上界，单位 m）：水平静止、无任何外部观测")
    print("="*78)
    print(f"{'t(s)':>5} | {'1 deg/h BI':>11} {'5 deg/h BI':>11} {'10 deg/h BI':>11} | {'ARW0.2':>8} {'ARW0.5':>8} {'ARW0.8':>8} | {'0.5mg':>8} {'5mg':>8} | {'180ug':>7}")
    for T in [1,5,10,30,60,120,300,600]:
        r=[analytic(T,gb,arw,0,0) for gb,arw in [(1,0),(5,0),(10,0)]]
        # 单独成分（上表每格独立算，不叠加）
        gb1=analytic(T,1,0,0,0)[0]; gb5=analytic(T,5,0,0,0)[0]; gb10=analytic(T,10,0,0,0)[0]
        a02=analytic(T,0,0.2,0,0)[1]; a05=analytic(T,0,0.5,0,0)[1]; a08=analytic(T,0,0.8,0,0)[1]
        ab05=analytic(T,0,0,0.5,0)[2]; ab5=analytic(T,0,0,5,0)[2]
        an=analytic(T,0,0,0,180)[3]
        print(f"{T:>5} | {gb1:>11.3g} {gb5:>11.3g} {gb10:>11.3g} | {a02:>8.3g} {a05:>8.3g} {a08:>8.3g} | {ab05:>8.3g} {ab5:>8.3g} | {an:>7.3g}")
    print("\n换算：1 deg/s = 3600 deg/h；1 deg/h = 4.848e-6 rad/s；0.007 deg/s/sqrt(Hz) = 0.42 deg/sqrt(h)")
    print("\n" + "="*78)
    print("B. 蒙特卡洛（2000 次）：gyro BI=5 deg/h, ARW=0.5 deg/sqrt(h), accel bias=0.5 mg, accel noise=180 ug/sqrt(Hz), 200 Hz")
    print("   数值 = 位置误差 1-sigma (m)：随机部分 std + 常量部分中位")
    print("="*78)
    for T in [10,30,60,120,300]:
        t,p = monte_carlo(T, 0.005, 5.0, 0.5, 0.5, 180.0, nrun=2000, seed=42)
        pT = p[:,-1]
        print(f"T={T:>4}s | mean|p|={np.mean(np.abs(pT)):9.3g} m | median={np.median(pT):9.3g} m | p05={np.percentile(pT,5):9.3g} | p95={np.percentile(pT,95):9.3g} m | max={np.max(np.abs(pT)):9.3g} m")
    print("\nC. 与解析式对照（T=60s，分项，均值叠加）：")
    t,p = monte_carlo(60, 0.005, 5.0, 0.5, 0.5, 180.0, nrun=4000, seed=1)
    # 单独运行每个成分的同随机数估计
    for name,args in [("gyro bias 5deg/h",(5,0,0,0)),("ARW 0.5",(0,0.5,0,0)),("accel bias 0.5mg",(0,0,0.5,0)),("accel noise 180ug",(0,0,0,180))]:
        t2,pp = monte_carlo(60, 0.005, *args, nrun=2000, seed=2)
        print(f"  {name:22s}: MC std={np.std(pp[:,-1]):8.3g} m")
    print("\nD. 观测间隔 delta_t 内的位置漂移（m），单看 gyro bias 5deg/h + accel bias 0.5mg（上界估计）：")
    print(f"{'dt':>8} | {'timing':>18} | {'gyro 5deg/h':>12} {'accel 0.5mg':>12}")
    for dt,lab in [(0.005,"IMU 200Hz"),(0.033,"相机 30Hz"),(0.1,"GNSS 10Hz"),(1,"GNSS 1Hz"),(10,"丢 10s"),(60,"丢 60s"),(300,"丢 300s")]:
        pg=analytic(dt,5,0,0,0)[0]; pa=analytic(dt,0,0,0.5,0)[2]
        print(f"{dt:>8.3g} | {lab:>18} | {pg:>12.3g} {pa:>12.3g}")
