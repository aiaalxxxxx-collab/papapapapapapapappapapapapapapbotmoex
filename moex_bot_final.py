# -*- coding: utf-8 -*-
"""
МОEX-БОТ  ·  финальная рабочая версия  ·  28 бумаг  ·  10-минутный ТФ

Единственный файл, который нужен для работы. Самодостаточный: читает
10-минутные CSV из data/, считает индикаторы, торгует по правилу, печатает
отчёт. Не зависит от промежуточных скриптов проекта.

НЕ путать со старым moex_bot.py (SMA-тренд, 1h, 15 тикеров) — это другая,
устаревшая стратегия. Здесь — валидированная mean-reversion.

НАСТРОЙКА (подобрана на исправленном движке — без бага стакинга тикера;
  цель «CAGR 150%/год»; цена цели — DD ~32%; консервативный вариант expo=2.5
  даёт +122.5% при DD 24.7%):
  экспозиция 4.0   ·   траектория 8%/мес    ·   порог волатильности p55
  добор up 1.0     ·   тормоз dd_k 2        ·   плечо 7× (жёсткий кап в коде)
  вход: z<−2 & RSI<35 (лонг) / z>+2 & RSI>65 (шорт)
  удержание 14 баров   ·   макс. 10 позиций  ·   комиссия 0.04%/сторону

РЕЗУЛЬТАТ на 2023-08..2026-08 (28 бумаг):
  CAGR +158.1%  ·  просадка 32.2%  ·  Sharpe 1.86  ·  R² 0.914
  TRAIN +173.7%  ·  TEST (OOS) +121.2%  ·  walk-forward 5/5 OOS-блоков в плюсе
  по годам: 2023 +59.3% · 2024 +2.9% · 2025 +561.9% · 2026 +61.9% (7.5 мес)
  худший месяц −27.2%  ·  худший скользящий год −10.3%  ·  881 сделка, WR 57.7%
  подробно: ИТОГ_150.md

Честно: это не исполняет ордера. Бэктест + генератор сигналов. Для реальной
торговли нужен брокерский API (Smart-T / SberCIB) — см. README_Бот.md.

Запуск:
  python moex_bot_final.py                 # бэктест + отчёт
  python moex_bot_final.py --live          # живой сигнал: что открывать сейчас
  python moex_bot_final.py --live --equity 200000   # с другим балансом
"""
import argparse
import json
import numpy as np
import pandas as pd
import multi_tf as M

# ── НАСТРОЙКА ────────────────────────────────────────────────────────────────
UNIVERSE = ['SBER', 'GAZP', 'LKOH', 'GMKN', 'NVTK', 'MAGN', 'NLMK', 'CHMF',
            'TATN', 'PLZL', 'MOEX', 'SNGS', 'VTBR', 'MGNT',
            'AFKS', 'AFLT', 'ALRS', 'ENPG', 'FLOT', 'IRAO', 'MTLR', 'MTSS',
            'PHOR', 'POSI', 'ROSN', 'RTKM', 'RUAL', 'SBERP']

CFG = dict(expo=4.0, g=0.08, up=1.0, dd_k=2.0, mv_p=55,
           z_th=2.0, rsi_lo=35, rsi_hi=65, hold=14, maxp=10, lev=7.0,
           z_win=120, rsi_win=84, weight='z', same_day=True)
WARM = 200
DATA = 'data'
SUFFIX = '_10m'
BASE_MIN = 10


def load():
    """Загружает данные, укрупняет до 10м, считает индикаторы."""
    B = M.Base(SUFFIX, BASE_MIN, data=DATA, universe=UNIVERSE)
    tf = M.TF(B, 10, hold=CFG['hold'])
    O, C = tf.O, tf.C
    z, rsi, sd = tf.z, tf.rsi, tf.sd
    TIME = pd.DatetimeIndex(tf.TIME.values)
    MON = ((TIME.year - TIME.year[WARM]) * 12 + TIME.month - TIME.month[WARM]
           + (TIME.day - TIME.day[WARM]) / 30.44)
    CUT_BAR = int(tf.n * 0.70)
    v = sd[WARM:CUT_BAR].ravel()
    v = v[np.isfinite(v)]
    FLOORS = {p: float(np.percentile(v, p)) for p in (40, 55, 70)}
    DAY = np.array([str(t)[:10] for t in TIME])
    return dict(tf=tf, O=O, C=C, z=z, rsi=rsi, sd=sd, TIME=TIME, MON=MON,
                FLOORS=FLOORS, tks=B.tks, DAY=DAY)


def run(D, equity0=10000.0, base=None):
    """Прогон стратегии. Возвращает кривую счёта и список сделок."""
    tf, O, C, z, rsi, sd = D['tf'], D['O'], D['C'], D['z'], D['rsi'], D['sd']
    MON, DAY = D['MON'], D.get('DAY')
    if DAY is None:
        DAY = np.array([str(t)[:10] for t in D['TIME']])
    mv = D['FLOORS'][CFG['mv_p']]
    risk, lev = CFG['expo'] / CFG['lev'], CFG['lev']
    base = equity0 if base is None else base
    eq = peak = equity0
    pos, curve, trades = [], [equity0], []
    for i in range(WARM, tf.n):
        keep = []
        for p in pos:
            if i < p['x']:
                keep.append(p)
                continue
            xp = C[i, p['tk']]
            if not (np.isfinite(xp) and xp > 0):
                continue
            rt = (xp - p['e']) / p['e'] if p['s'] == 'L' else (p['e'] - xp) / p['e']
            pnl = p['sz'] * rt * p['lv'] - p['sz'] * p['lv'] * M.COMMISSION * 2.0
            eq += pnl
            trades.append(dict(t=str(D['TIME'][i])[:16], tk=D['tks'][p['tk']],
                               side=p['s'], ret=rt, pnl=pnl,
                               t0=str(D['TIME'][p['i0']])[:16],
                               notional=p['sz'] * p['lv'], lv=p['lv'],
                               eq0=p['eq0'], i0=p['i0'], i1=i))
        pos = keep
        curve.append(eq)
        peak = max(peak, eq)
        if eq <= 100:
            break
        if i >= tf.n - CFG['hold'] - 1:
            continue
        vok = np.isfinite(sd[i]) & (sd[i] >= mv)
        lo = (z[i] < -CFG['z_th']) & np.isfinite(z[i]) & (rsi[i] < CFG['rsi_lo']) \
            & np.isfinite(rsi[i]) & vok
        so = (z[i] > CFG['z_th']) & np.isfinite(z[i]) & (rsi[i] > CFG['rsi_hi']) \
            & np.isfinite(rsi[i]) & vok
        cd = ([('L', j, abs(z[i, j])) for j in np.where(lo)[0]]
              + [('S', j, abs(z[i, j])) for j in np.where(so)[0]])
        free = CFG['maxp'] - len(pos)
        if not cd or free <= 0:
            continue
        cd.sort(key=lambda x: x[2], reverse=True)
        cd = cd[:free]
        # БАГ-ФИКС: нельзя держать две позиции в одном тикере одновременно.
        # Иначе движок стакал до 5 лотов одной бумаги, концентрируя риск.
        held_tk = {p['tk'] for p in pos}
        cd = [c for c in cd if c[1] not in held_tk]
        if not cd:
            continue
        if CFG['same_day']:
            cd = [c for c in cd if DAY[i + 1 + CFG['hold']] == DAY[i + 1]]
            if not cd:
                continue
        dd = 1 - eq / peak if peak > 0 else 0.0
        cr = min(risk * max(0.4, 1 - dd * CFG['dd_k']), risk * 1.2)
        cl = lev * max(0.6, 1 - dd)
        cr *= float(np.clip(base * (1.0 + CFG['g']) ** MON[i] / eq, 0.15,
                            CFG['up']))
        # глобальный кап: суммарный номинал ВСЕХ открытых позиций <= lev * свои
        open_not = sum(p['sz'] * p['lv'] for p in pos)
        room = eq * lev - open_not
        if room <= 0:
            continue
        new_not = min(eq * cr * cl, room)
        if CFG['weight'] == 'z':
            w = np.array([c[2] for c in cd], dtype=float)
            w = w / w.sum()
        else:
            w = np.full(len(cd), 1.0 / len(cd))
        for (s, j, _), ww in zip(cd, w):
            e = O[i + 1, j]
            if np.isfinite(e) and e > 0:
                pos.append({'s': s, 'tk': j, 'e': e, 'x': i + 1 + CFG['hold'],
                            'sz': new_not * ww / cl, 'lv': cl,
                            'i0': i + 1, 'eq0': eq})
    a = np.array(curve)
    # a[k] соответствует бару WARM+k-1, поэтому стартовая точка индекса на 1 раньше
    start = max(0, WARM - 1)
    idx = D['TIME'][start:min(start + len(a), len(D['TIME']))]
    return pd.Series(a[:len(idx)], index=idx), trades


def metrics(D, s):
    """Полная статистика: CAGR, DD, по годам, TRAIN/TEST."""
    st = M.stats(s)
    d = s.resample('D').last().dropna()
    r2 = float(np.corrcoef(np.arange(len(d)), np.log(d.values))[0, 1] ** 2)
    mo = d.resample('M').last()
    mo = pd.concat([pd.Series([float(d.iloc[0])],
                              index=[mo.index[0] - pd.offsets.MonthEnd()]), mo])
    mr = mo.pct_change().dropna()
    w3 = ((1 + mr).rolling(3).apply(np.prod, raw=True) - 1).dropna()
    yr = st['yearly']
    cut_ts = pd.Timestamp(D['tf'].TIME.iloc[int(D['tf'].n * 0.70)])
    dt, de = d[d.index <= cut_ts], d[d.index > cut_ts]
    return dict(cagr=st['cagr'], dd=st['dd'], sharpe=st['sharpe'],
                r2=r2, m_mean=float(mr.mean()), m_sd=float(mr.std()),
                m_min=float(mr.min()), w3_min=float(w3.min()),
                yearly=yr, worst_year=min(yr.values()),
                roll_min=st['roll_min'], final=float(s.iloc[-1]),
                train=M.stats(dt)['cagr'], test=M.stats(de)['cagr'],
                m_pos=int((mr > 0).sum()), m_n=len(mr))


def live(D, equity=100000.0, base=None):
    """Живой сигнал на последнем закрытом баре."""
    base_given = base is not None
    base = equity if base is None else base
    tf, O, C, z, rsi, sd = D['tf'], D['O'], D['C'], D['z'], D['rsi'], D['sd']
    MON = D['MON']
    i = tf.n - 1
    mv = D['FLOORS'][CFG['mv_p']]
    dd = 0.0
    risk = CFG['expo'] / CFG['lev']
    cr = min(risk * max(0.4, 1 - dd * CFG['dd_k']), risk * 1.2)
    # траектория как в run(): base*(1+g)^месяцы/equity, при отсутствии base — 1.0
    if base_given:
        traj = float(np.clip(base * (1.0 + CFG['g']) ** MON[i] / equity,
                             0.15, CFG['up']))
    else:
        traj = 1.0
    cr *= traj
    cl = CFG['lev'] * max(0.6, 1 - dd)
    vok = np.isfinite(sd[i]) & (sd[i] >= mv)
    lo = (z[i] < -CFG['z_th']) & np.isfinite(z[i]) & (rsi[i] < CFG['rsi_lo']) \
        & np.isfinite(rsi[i]) & vok
    so = (z[i] > CFG['z_th']) & np.isfinite(z[i]) & (rsi[i] > CFG['rsi_hi']) \
        & np.isfinite(rsi[i]) & vok
    cd = ([('L', j, abs(z[i, j])) for j in np.where(lo)[0]]
          + [('S', j, abs(z[i, j])) for j in np.where(so)[0]])
    cd.sort(key=lambda x: x[2], reverse=True)
    sel = cd[:CFG['maxp']]
    if CFG['same_day']:
        # выход уложится в ту же сессию? (слот входа + hold <= баров в дне)
        DAY = D.get('DAY')
        if DAY is None:
            DAY = np.array([str(t)[:10] for t in D['TIME']])
        day = DAY[i]
        b_day = int((DAY == day).sum())
        slot = int((DAY[:i + 1] == day).sum()) - 1
        if slot + 1 + CFG['hold'] > b_day - 1:
            sel = []
    return dict(time=str(D['TIME'][i])[:16], equity=equity, base=base,
                traj=traj, risk=cr, lev=cl, mv=mv,
                signals=[dict(tk=D['tks'][j], side=s, z=float(z[i, j]),
                              rsi=float(rsi[i, j]), vol=float(sd[i, j]),
                              size=float(equity * cr / len(sel)) if sel else 0.0)
                         for s, j, _ in sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', action='store_true', help='живой сигнал')
    ap.add_argument('--equity', type=float, default=100000.0)
    ap.add_argument('--base', type=float, default=None)
    ap.add_argument('--equity0', type=float, default=10000.0,
                    help='стартовый счёт для бэктеста')
    args = ap.parse_args()

    D = load()
    print('%d бумаг, %s..%s, порог p%d = %.4f%%'
          % (len(D['tks']), str(D['TIME'][0])[:10], str(D['TIME'][-1])[:10],
             CFG['mv_p'], 100 * D['FLOORS'][CFG['mv_p']]))

    if args.live:
        r = live(D, args.equity, args.base)
        print('\n' + '=' * 78)
        print('ЖИВОЙ СИГНАЛ  ·  %s  ·  баланс %.0f руб' % (r['time'], r['equity']))
        print('=' * 78)
        print('множитель траектории %.2f   риск на сделку %.2f%%   плечо %.1f×'
              % (r['traj'], 100 * r['risk'], r['lev']))
        if not r['signals']:
            print('\nСИГНАЛОВ НЕТ: стратегия ждёт (торгует ~3% баров).')
        else:
            print('\n%-8s %-6s %9s %7s %9s %12s' %
                  ('бумага', 'сторона', 'z-score', 'RSI', 'волат', 'размер, руб'))
            print('-' * 60)
            for sg in r['signals']:
                print('%-8s %-6s %+8.2f %6.0f %8.4f%% %12.0f' %
                      (sg['tk'], 'ЛОНГ' if sg['side'] == 'L' else 'ШОРТ',
                       sg['z'], sg['rsi'], 100 * sg['vol'], sg['size']))
            print('-' * 60)
            print('позиций: %d   держать %d баров (%d мин), закрыть по рынку'
                  % (len(r['signals']), CFG['hold'], CFG['hold'] * 10))
        json.dump(r, open('LIVE_signal.json', 'w'), ensure_ascii=False,
                  indent=1, default=float)
        print('\nLIVE_signal.json сохранён')
        return

    # бэктест
    s, trades = run(D, args.equity0, args.base)
    m = metrics(D, s)
    print('\n' + '=' * 78)
    print('БЭКТЕСТ  ·  настройка BEST (e%.1f g%.0f%% p%d)'
          % (CFG['expo'], 100 * CFG['g'], CFG['mv_p']))
    print('=' * 78)
    print('CAGR:          %+.1f%%' % (100 * m['cagr']))
    print('просадка:      %.1f%%' % (100 * m['dd']))
    print('Sharpe:        %.2f' % m['sharpe'])
    print('R² (ровность):  %.3f' % m['r2'])
    print('худший месяц:  %+.1f%%   худший квартал: %+.1f%%'
          % (100 * m['m_min'], 100 * m['w3_min']))
    print('месяцев в плюсе: %d из %d' % (m['m_pos'], m['m_n']))
    print('счёт: %.0f → %.0f' % (args.equity0, m['final']))
    print('\nпо годам:')
    for y, v in sorted(m['yearly'].items()):
        print('  %d  %+.1f%%' % (y, 100 * v))
    print('\nTRAIN: %+.1f%%   TEST: %+.1f%%' % (100 * m['train'], 100 * m['test']))
    print('сделок: %d' % len(trades))

    s.to_csv('BOT_equity.csv')
    pd.DataFrame(trades).to_csv('BOT_trades.csv', index=False)
    json.dump(dict(params=CFG, universe=UNIVERSE,
                   metrics={k: v for k, v in m.items() if k != 'yearly'},
                   yearly={str(y): v for y, v in m['yearly'].items()}),
              open('BOT_params.json', 'w'), ensure_ascii=False, indent=1,
              default=float)
    print('\nсохранено: BOT_equity.csv, BOT_trades.csv, BOT_params.json')


if __name__ == '__main__':
    main()
