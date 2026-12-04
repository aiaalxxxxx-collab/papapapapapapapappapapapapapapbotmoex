# -*- coding: utf-8 -*-
"""
ПАПИН ПОДАРОЧНЫЙ БОТ · MOEX · 28 бумаг · 10-минутный ТФ

Принципы (специально для подарка):
  • БЕЗ ПЛЕЧА — сумма всех позиций не превышает счёт (только свои деньги).
  • БЕЗ МАРТИНГЕЙЛА — размер позиции фиксирован (12.5% счёта), не разгоняется
    на просадке.
  • РЕАЛЬНЫЕ ИЗДЕРЖКИ — комиссия 0.04% + спред/проскальзывание 0.05%
    на каждую сторону сделки.
  • Стратегия mean-reversion: покупаем, когда цена сильно отклонилась вниз
    от среднего (z < −2 и RSI < 35), продаём, когда вверх (z > +2 и RSI > 65).
    Держим 18 баров (3 часа), затем закрываем. Работает и в лонг, и в шорт,
    поэтому не зависит от направления рынка.

Запуск:
  python papa_bot.py --equity 100000          # бэктест + отчёт
  python papa_bot.py --live --equity 100000   # что покупать/продавать сейчас
"""
import argparse
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import multi_tf as M
import moex_bot_final as F

# ── настройки подарка ───────────────────────────────────────────────────────
MAXP = 8             # максимум 8 позиций одновременно
HOLD = 18            # держим 18 баров = 3 часа
Z_TH = 2.0           # порог отклонения от среднего
RSI_LO, RSI_HI = 35, 65
FRAC = 0.125         # 12.5% счёта на позицию (8 × 12.5% = 100%, без плеча)
COMM = 0.0004        # комиссия 0.04%/сторона
SLIP = 0.0005        # спред+проскальзывание 0.05%/сторона
EQUITY0 = 100000.0
WARM = 200


def load():
    B = M.Base(F.SUFFIX, F.BASE_MIN, data=F.DATA, universe=F.UNIVERSE)
    tf = M.TF(B, 10, hold=HOLD)
    TIME = pd.DatetimeIndex(tf.TIME.values)
    DAY = np.array([str(t)[:10] for t in TIME])
    return dict(tf=tf, O=tf.O, C=tf.C, z=tf.z, rsi=tf.rsi, sd=tf.sd,
                TIME=TIME, tks=B.tks, DAY=DAY)


def run_gift_backtest(equity0=EQUITY0, start=WARM, end=None):
    """Бэктест: без плеча, фиксированный размер позиции, реальные издержки."""
    D = load()
    tf, O, C, z, rsi, sd = D['tf'], D['O'], D['C'], D['z'], D['rsi'], D['sd']
    TIME, DAY, tks = D['TIME'], D['DAY'], D['tks']
    end = tf.n if end is None else end
    mv = tf.vol_p(WARM, int(tf.n * 0.70), 55)
    eq = equity0
    pos, curve, trades = [], [equity0], []
    for i in range(start, end):
        keep = []
        for p in pos:
            if i < p['x']:
                keep.append(p)
                continue
            xp = C[i, p['tk']]
            if not (np.isfinite(xp) and xp > 0):
                continue
            rt = (xp - p['e']) / p['e'] if p['s'] == 'L' else (p['e'] - xp) / p['e']
            costs = p['sz'] * (COMM + SLIP) * 2.0
            pnl = p['sz'] * rt - costs
            eq += pnl
            trades.append(dict(t=str(TIME[i])[:16], tk=tks[p['tk']],
                               side=p['s'], ret=rt, pnl=pnl,
                               t0=str(TIME[p['i0']])[:16], i0=p['i0'], i1=i))
        pos = keep
        curve.append(eq)
        if eq <= equity0 * 0.10:
            break
        if i >= end - HOLD - 1:
            continue
        vok = np.isfinite(sd[i]) & (sd[i] >= mv)
        lo = (z[i] < -Z_TH) & np.isfinite(z[i]) & (rsi[i] < RSI_LO) \
            & np.isfinite(rsi[i]) & vok
        so = (z[i] > Z_TH) & np.isfinite(z[i]) & (rsi[i] > RSI_HI) \
            & np.isfinite(rsi[i]) & vok
        cd = ([('L', j, abs(z[i, j])) for j in np.where(lo)[0]]
              + [('S', j, abs(z[i, j])) for j in np.where(so)[0]])
        free = MAXP - len(pos)
        if not cd or free <= 0:
            continue
        cd.sort(key=lambda x: x[2], reverse=True)
        cd = cd[:free]
        held = {p['tk'] for p in pos}
        cd = [c for c in cd if c[1] not in held]
        if not cd:
            continue
        if DAY[i + 1 + HOLD] != DAY[i + 1]:
            continue
        invested = sum(p['sz'] for p in pos)
        cash = max(0.0, eq - invested)      # без плеча: только свободные деньги
        per = eq * FRAC
        for s, j, _ in cd:
            e = O[i + 1, j]
            if np.isfinite(e) and e > 0:
                sz = min(per, cash)
                if sz <= 0:
                    break
                pos.append({'s': s, 'tk': j, 'e': e, 'x': i + 1 + HOLD,
                            'sz': sz, 'i0': i + 1})
                cash -= sz
    a = np.array(curve)
    start_i = max(0, start - 1)
    idx = TIME[start_i:min(start_i + len(a), len(TIME))]
    return pd.Series(a[:len(idx)], index=idx), trades


def monthly_returns(s):
    d = s.resample('D').last().dropna()
    mo = d.resample('ME').last()
    mo = pd.concat([pd.Series([float(d.iloc[0])],
                              index=[mo.index[0] - pd.offsets.MonthEnd()]), mo])
    return mo.pct_change().dropna()


def main():
    ap = argparse.ArgumentParser(description='Папин подарочный MOEX-бот')
    ap.add_argument('--equity', type=float, default=EQUITY0)
    ap.add_argument('--live', action='store_true',
                    help='Показать текущий сигнал')
    args = ap.parse_args()

    print('=' * 62)
    print('ПАПИН ИНВЕСТИЦИОННЫЙ РОБОТ (без плеча, только свои средства)')
    print('=' * 62)

    if args.live:
        F.CFG.update(dict(expo=1.0, lev=1.0, hold=HOLD, g=0.02, up=1.0,
                          dd_k=2.0, maxp=MAXP, mv_p=55, z_th=Z_TH,
                          rsi_lo=RSI_LO, rsi_hi=RSI_HI,
                          weight='z', same_day=True))
        D = F.load()
        r = F.live(D, args.equity, args.equity)
        print('Время: %s | Баланс: %.0f ₽' % (r['time'], args.equity))
        if not r['signals']:
            print('Статус: сигналов нет, бот ждёт.')
        else:
            print('\nРЕКОМЕНДАЦИИ:')
            for sg in r['signals']:
                print('  %-6s %-5s | z=%+.2f RSI=%.0f | %.0f ₽'
                      % (sg['tk'], 'ЛОНГ' if sg['side'] == 'L' else 'ШОРТ',
                         sg['z'], sg['rsi'], sg['size']))
        return

    s, tr = run_gift_backtest(args.equity)
    st = M.stats(s)
    mr = monthly_returns(s)
    t = pd.DataFrame(tr)
    tot = s.iloc[-1] / s.iloc[0] - 1
    print('Период:            %s .. %s' % (str(s.index[0])[:10],
                                            str(s.index[-1])[:10]))
    print('Стартовый капитал: %.0f ₽' % args.equity)
    print('Итог:              %.0f ₽ (%+.1f%%)' % (s.iloc[-1], 100 * tot))
    print('Доходность в год:  %+.1f%%' % (100 * st['cagr']))
    print('Макс. просадка:    %.1f%%' % (100 * st['dd']))
    print('Сделок:            %d' % len(tr))
    print('Прибыльных:        %.1f%%' % (100 * (t['pnl'] > 0).mean()))
    print('Лучший месяц:      %+.1f%%' % (100 * mr.max()))
    print('Худший месяц:      %+.1f%%' % (100 * mr.min()))
    print('По годам:          ' + '  '.join(
        '%d %+.1f%%' % (y, 100 * v) for y, v in sorted(st['yearly'].items())))
    s.to_csv('PAPA_equity.csv')
    pd.DataFrame(tr).to_csv('PAPA_trades.csv', index=False)


if __name__ == '__main__':
    main()
