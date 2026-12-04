# -*- coding: utf-8 -*-
"""
МОEX-БОТ: ПОДАРОЧНЫЙ ПАКЕТ ДЛЯ ПАПЫ (БЕЗ ПЛЕЧА, ПЕСОЧНИЦА / РЕАЛ)
- Без плеча (lev=1.0)
- Без мартингейла
- С реальными издержками
- Простой запуск одной командой
"""
import argparse
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import multi_tf as M
import moex_bot_final as F

# Подарочные константы: только свои деньги, без плеча, тихий консервативный режим
CFG_GIFT = dict(expo=1.0, lev=1.0, hold=18, g=0.02, up=1.0, dd_k=2.0,
                maxp=5, mv_p=55, z_th=2.2, rsi_lo=30, rsi_hi=70,
                weight='z', same_day=True)

def setup_gift_config():
    F.CFG.update(CFG_GIFT)

def run_gift_backtest(equity0=100000.0):
    setup_gift_config()
    D = F.load()
    tf, O, C, z, rsi, sd = D['tf'], D['O'], D['C'], D['z'], D['rsi'], D['sd']
    TIME, DAY, tks = D['TIME'], D['DAY'], D['tks']
    mv = tf.vol_p(200, int(tf.n * 0.70), 55)
    eq = peak = equity0
    pos, curve, trades = [], [equity0], []
    
    for i in range(200, tf.n):
        keep = []
        for p in pos:
            if i < p['x']:
                keep.append(p)
                continue
            xp = C[i, p['tk']]
            if not (np.isfinite(xp) and xp > 0):
                continue
            rt = (xp - p['e']) / p['e'] if p['s'] == 'L' else (p['e'] - xp) / p['e']
            notional = p['sz']
            costs = notional * (0.0004 + 0.0005) * 2.0  # комиссия + спред
            pnl = p['sz'] * rt - costs
            eq += pnl
            trades.append(dict(t=str(TIME[i])[:16], tk=tks[p['tk']],
                               side=p['s'], ret=rt, pnl=pnl))
        pos = keep
        curve.append(eq)
        peak = max(peak, eq)
        if eq <= equity0 * 0.1:
            break
        if i >= tf.n - 19:
            continue
        vok = np.isfinite(sd[i]) & (sd[i] >= mv)
        lo = (z[i] < -2.2) & np.isfinite(z[i]) & (rsi[i] < 30) & np.isfinite(rsi[i]) & vok
        so = (z[i] > 2.2) & np.isfinite(z[i]) & (rsi[i] > 70) & np.isfinite(rsi[i]) & vok
        cd = ([('L', j, abs(z[i, j])) for j in np.where(lo)[0]]
              + [('S', j, abs(z[i, j])) for j in np.where(so)[0]])
        free = 5 - len(pos)
        if not cd or free <= 0:
            continue
        cd.sort(key=lambda x: x[2], reverse=True)
        cd = cd[:free]
        held = {p['tk'] for p in pos}
        cd = [c for c in cd if c[1] not in held]
        if not cd:
            continue
        if DAY[i + 1 + 18] != DAY[i + 1]:
            continue
        
        new_not = (eq * 0.15) / len(cd)  # 15% капитала на сделку, без плеча
        for s, j, _ in cd:
            e = O[i + 1, j]
            if np.isfinite(e) and e > 0:
                pos.append({'s': s, 'tk': j, 'e': e, 'x': i + 1 + 18,
                            'sz': new_not, 'lv': 1.0})
                            
    s = pd.Series(curve, index=TIME[199:199+len(curve)])
    return s, trades

def main():
    ap = argparse.ArgumentParser(description='Папин подарочный MOEX-бот')
    ap.add_argument('--equity', type=float, default=100000.0)
    ap.add_argument('--live', action='store_true', help='Показать текущий сигнал для папы')
    args = ap.parse_args()

    print('=' * 60)
    print('ПАПИН ИНВЕСТИЦИОННЫЙ РОБОТ (Без плеча, строго свои средства)')
    print('=' * 60)
    
    if args.live:
        setup_gift_config()
        D = F.load()
        r = F.live(D, args.equity, args.equity)
        print(f'Время проверки: {r["time"]} | Баланс: {args.equity:,.0f} ₽')
        if not r['signals']:
            print('Статус: Сейчас рынок спокоен, бот ждёт точку входа.')
        else:
            print('\nРЕКОМЕНДАЦИИ К ПОКУПКЕ:')
            for sg in r['signals']:
                print(f' - Тикер: {sg["tk"]:<6} | Направление: {"ЛОНГ" if sg["side"]=="L" else "ШОРТ"} | Сумма: {sg["size"]:,.0f} ₽')
    else:
        s, tr = run_gift_backtest(args.equity)
        tot = s.iloc[-1] / s.iloc[0] - 1
        max_dd = float((1 - s / s.cummax()).max())
        print(f'Стартовый капитал: {args.equity:,.0f} ₽')
        print(f'Итог за период:    {s.iloc[-1]:,.0f} ₽ ({tot:+.1%})')
        print(f'Макс. просадка:    {max_dd:.1%}')
        print(f'Всего сделок:      {len(tr)}')
        print('\nБот полностью готов к установке. Передайте репозиторий папе!')

if __name__ == '__main__':
    main()
