"""
功能：AC 增益/相位残差遍历仿真，输出 .md 测试报告
说明：链路与 full_chain_simu 一致（复用 vaau_lib 全链路，经 test_all.run_one_combo 计算指标）
      AC 增益残差（天线间增益最大偏差）0~1.0 dB，步进 0.1 dB
      AC 相位残差（天线间相位最大偏差）0~2.5 度，步进 0.2 度
      固定随机种子，使各幅值下 AC 残差为同一随机图案（便于比较趋势）
用法：py -3 simu/ac_residual_sweep.py
作者：戴征坚
"""

import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "GUI" / "simu_case"))
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "lib" / "dLib"))
sys.path.insert(0, str(ROOT / "simu"))

import numpy as np

import test_all as ta

REPORT_DIR = ROOT / "测试报告"
GAIN_VALS = [round(0.1 * k, 1) for k in range(11)]  # 0 ~ 1.0 dB，步进 0.1
PHI_VALS = [round(0.2 * k, 1) for k in range(13)] + [2.5]  # 0 ~ 2.5 度，步进 0.2
SEED = 20261126


def _base_cfg():
    cfg = copy.deepcopy(ta.BASELINE)
    cfg["MIMO"].update(n_port=4, n_row=4, n_col=8, n_sub_row=3, n_polar=1,
                       theta=[10, 20, -15, -25], phi=[-45, 35, -25, 20],
                       zf_flag=True, snr_pinv=35.0, rand_dir=False,
                       ac_gain_re=0.0, ac_phi_re=0.0, seed=SEED)
    cfg["TRANS"].update(dis_snr=70.0, nois_snr=60.0, cfr_gate=0.0)
    return cfg


def _fmt(v):
    return "-" if v is None else f"{v:.2f}"


def _table(f, title, res, key):
    f.write(f"\n### {title[0]}\n\n{title[1]}\n\n")
    f.write("| 增益残差(dB)\\相位残差(度) | " +
            " | ".join(f"{p:g}" for p in PHI_VALS) + " |\n")
    f.write("|" + "---|" * (len(PHI_VALS) + 1) + "\n")
    for g in GAIN_VALS:
        cells = " | ".join(_fmt(res[(g, p)][key]) for p in PHI_VALS)
        f.write(f"| {g:g} | {cells} |\n")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md_path = REPORT_DIR / "AC残差遍历仿真.md"

    t0 = time.time()
    res = {}
    for ig, g in enumerate(GAIN_VALS):
        for iphi, p in enumerate(PHI_VALS):
            cfg = _base_cfg()
            cfg["MIMO"]["ac_gain_ant"] = float(g)
            cfg["MIMO"]["ac_phi_ant"] = float(p)
            rec = ta.run_one_combo(cfg, None)
            res[(g, p)] = {
                "evm_avg": rec["evm_avg"],
                "ue_evm_avg": rec["ue_evm_avg"],
                "snr_avg": rec["snr_avg"],
                "ue_snr_avg": rec["ue_snr_avg"],
                "ota": rec["ue_snr_avg"] - rec["snr_avg"],
            }
            print(f"[AC] gain={g:g}dB phi={p:g}度 完成，UE 平均 EVM {rec['ue_evm_avg']:.2f}%，"
                  f"耗时 {time.time() - t0:.0f}s", flush=True)

    r00, rmax = res[(0.0, 0.0)], res[(GAIN_VALS[-1], PHI_VALS[-1])]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# AC 增益/相位残差遍历仿真\n\n")
        f.write("> 作者：无线院RCH系统部   戴征坚\n\n")
        f.write("## 1. 仿真说明\n\n")
        f.write(f"1. 链路与 full_chain_simu 一致：32 阵元(4×8×3)、4 流、64QAM，"
                f"CFR 关闭，DPD/PA 失真 SNR 70dB，链路白噪声 SNR 60dB。\n")
        f.write(f"2. AC 增益残差（天线间增益最大偏差，±范围）遍历：0~{GAIN_VALS[-1]:g} dB，"
                f"步进 0.1 dB。\n")
        f.write(f"3. AC 相位残差（天线间相位最大偏差，±范围）遍历：0~{PHI_VALS[-1]:g} 度，"
                f"步进 0.2 度。\n")
        f.write(f"4. AC 残差随机种子固定为 {SEED}（各幅值使用同一随机图案，仅随幅值缩放），"
                f"便于比较趋势。\n")
        f.write("5. 指标口径：通道 EVM 由误差 SNR 折算，UE EVM 为星座图解调 EVM，"
                "UE SNR 由 UE EVM 折算；OTA 收益 = UE 平均 SNR − 通道平均 SNR。\n")
        f.write("\n## 2. 仿真结果\n")
        _table(f, ("2.1 通道平均EVM", "表格说明：通道平均EVM（EVM：%）"), res, "evm_avg")
        _table(f, ("2.2 UE平均EVM", "表格说明：UE平均EVM（EVM：%）"), res, "ue_evm_avg")
        _table(f, ("2.3 通道平均SNR", "表格说明：通道平均SNR（SNR：dB）"), res, "snr_avg")
        _table(f, ("2.4 UE平均SNR", "表格说明：UE平均SNR（SNR：dB）"), res, "ue_snr_avg")
        _table(f, ("2.5 UE平均OTA收益", "表格说明：UE平均OTA收益（收益：dB）"), res, "ota")
        f.write("\n## 3. 结论\n\n")
        f.write(f"1. 无 AC 残差（0 dB/0°）时：通道平均EVM {r00['evm_avg']:.2f}%，"
                f"UE 平均EVM {r00['ue_evm_avg']:.2f}%，通道平均SNR {r00['snr_avg']:.2f} dB，"
                f"UE 平均OTA收益 {r00['ota']:.2f} dB。\n")
        f.write(f"2. 最大残差（{GAIN_VALS[-1]:g} dB/{PHI_VALS[-1]:g}°）时：通道平均EVM "
                f"{rmax['evm_avg']:.2f}%，UE 平均EVM {rmax['ue_evm_avg']:.2f}%，"
                f"通道平均SNR {rmax['snr_avg']:.2f} dB，UE 平均OTA收益 {rmax['ota']:.2f} dB。\n")
        f.write("3. 总体上 AC 增益/相位残差越大，通道与 UE 的 EVM 越大、SNR 与 OTA 收益越低；"
                "可按上表结合 64QAM≤8%、256QAM≤3.5%、1024QAM≤2.5% 的 EVM 门限判断各残差组合是否满足。\n")
    print(f"[MD] 报告完成：{md_path}，总耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
