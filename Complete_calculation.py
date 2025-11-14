#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
期货超跌反弹策略 - 完整回测计算脚本
包含两种计算方法：
1. 理论计算法（分析报告方法）→ 55.78%
2. 蒙特卡洛模拟法（实际回测）→ 14.86%
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

class Config:
    """统一配置参数"""
    # 资金参数
    INITIAL_CAPITAL = 100000
    POSITION_RATIO = 0.30
    
    # 成本参数
    COMMISSION_RATE = 0.0005  # 手续费率0.05%
    SLIPPAGE_PCT = 0.05       # 滑点占反弹的5%
    
    # 执行参数
    EXECUTION_RATE = 0.40     # 信号执行率40%
    REBOUND_DISCOUNT = 0.70   # 反弹折扣70%
    
    # 交易限制
    MAX_TRADES_PER_DAY = 2
    BACKTEST_YEARS = 5
    TARGET_TRADES_PER_YEAR = 346

    # 卖掉时间
    rebound_key = "avg_rebound_5min"
    

# ==================== 方法1: 理论计算（分析报告方法） ====================

class TheoreticalCalculator:
    """理论计算器 - 分析报告使用的方法"""
    
    @staticmethod
    def calculate_single_trade_return(avg_rebound_pct, config=Config):
        """
        计算单次交易的净收益率
        
        参数:
            avg_rebound_pct: 品种平均反弹百分比
        
        返回:
            single_return: 单次交易净收益率（小数）
        """
        # 步骤1: 应用反弹折扣
        effective_rebound_pct = avg_rebound_pct * config.REBOUND_DISCOUNT
        
        # 步骤2: 扣除滑点
        after_slippage_pct = effective_rebound_pct * (1 - config.SLIPPAGE_PCT)
        
        # 步骤3: 转换为小数
        gross_return = after_slippage_pct / 100
        
        # 步骤4: 扣除手续费
        net_return = gross_return - config.COMMISSION_RATE
        
        # 步骤5: 应用仓位比例
        position_return = net_return * config.POSITION_RATIO
        
        return position_return
    
    @staticmethod
    def calculate_annualized_return_simple(single_return, trades_per_year):
        """
        简单年化收益率计算
        
        公式: 年化收益 = 单次收益 × 年交易次数
        """
        return single_return * trades_per_year * 100
    
    @staticmethod
    def calculate_annualized_return_compound(single_return, trades_per_year, years=1):
        """
        复利年化收益率计算
        
        公式: 年化收益 = ((1 + 单次收益)^年交易次数)^(1/年数) - 1
        """
        total_trades = trades_per_year * years
        total_return = (1 + single_return) ** total_trades - 1
        annualized = ((1 + total_return) ** (1/years) - 1) * 100
        return annualized
    
    @staticmethod
    def run_calculation(variety_data, config=Config):
        """运行理论计算"""
        print("=" * 80)
        print("方法1: 理论计算（分析报告方法）")
        print("=" * 80)
        print()
        
        results = []
        
        # 计算每个品种
        for idx, row in variety_data.iterrows():
            variety = row['variety'] # 品种
            exchange = row['exchange'] # 交易所
            total_signals = int(row['total_oversold_signals']) # 超卖信号数
            avg_rebound = row[rebound_key] # 平均5min反弹
            total_bars = int(row['total_bars']) # k线数
            
            # 计算实际年限
            actual_years = total_bars / 240 / 365.25 
            
            # 信号频率
            signals_per_year = total_signals / actual_years if actual_years > 0 else 0
            
            # 限制在回测范围
            signals_in_backtest = min(
                signals_per_year * config.BACKTEST_YEARS,
                config.BACKTEST_YEARS * 240 * config.MAX_TRADES_PER_DAY
            )
            
            # 可执行交易
            executable_trades = int(signals_in_backtest * config.EXECUTION_RATE)
            trades_per_year = executable_trades / config.BACKTEST_YEARS
            
            # 单次收益
            single_return = TheoreticalCalculator.calculate_single_trade_return(
                avg_rebound, config
            )
            
            # 年化收益
            annual_return_simple = TheoreticalCalculator.calculate_annualized_return_simple(
                single_return, trades_per_year
            )
            
            annual_return_compound = TheoreticalCalculator.calculate_annualized_return_compound(
                single_return, trades_per_year, config.BACKTEST_YEARS
            )
            
            results.append({
                'exchange': exchange,
                'variety': variety,
                'avg_rebound_pct': avg_rebound,
                'single_return_pct': single_return * 100,
                'trades_per_year': trades_per_year,
                'executable_trades': executable_trades,
                'annual_return_simple': annual_return_simple,
                'annual_return_compound': annual_return_compound
            })
        
        results_df = pd.DataFrame(results)
        
        # 加权平均（按交易次数）
        total_trades = results_df['executable_trades'].sum()
        weighted_return = (
            (results_df['annual_return_compound'] * results_df['executable_trades']).sum()
            / total_trades
        )
        
        print("【计算步骤示例 - 以JM品种为例】")
        print("-" * 80)
        ic_data = results_df[results_df['variety'] == 'JM'].iloc[0]
        print(f"1. 原始平均反弹:           {ic_data['avg_rebound_pct']:.3f}%")
        print(f"2. 应用70%折扣:            {ic_data['avg_rebound_pct'] * 0.7:.3f}%")
        print(f"3. 扣除5%滑点:             {ic_data['avg_rebound_pct'] * 0.7 * 0.95:.3f}%")
        print(f"4. 扣除0.05%手续费后:      {ic_data['single_return_pct']:.3f}%")
        print(f"5. 年交易次数:             {ic_data['trades_per_year']:.0f} 笔")
        print(f"6. 简单年化收益:           {ic_data['annual_return_simple']:.2f}%")
        print(f"7. 复利年化收益:           {ic_data['annual_return_compound']:.2f}%")
        print()
        
        print("【所有品种汇总】")
        print("-" * 80)
        print(f"{'品种':<6} {'交易所':<8} {'年交易':<10} {'单次收益':<12} {'年化收益(复利)':<15}")
        print("-" * 80)
        for _, row in results_df.iterrows():
            print(f"{row['variety']:<6} {row['exchange']:<8} "
                  f"{row['trades_per_year']:>8.0f}笔  "
                  f"{row['single_return_pct']:>10.3f}%  "
                  f"{row['annual_return_compound']:>13.2f}%")
        print()
        
        print("【整体结果】")
        print("-" * 80)
        print(f"总可执行交易:              {total_trades:.0f} 笔")
        print(f"年均交易次数:              {total_trades/config.BACKTEST_YEARS:.0f} 笔")
        print(f"**加权年化收益率(复利):    {weighted_return:.2f}%**")
        print()
        
        return results_df, weighted_return

# ==================== 方法2: 蒙特卡洛模拟 ====================

class MonteCarloBacktest:
    """蒙特卡洛回测模拟"""
    
    def __init__(self, variety_data, config=Config):
        self.variety_data = variety_data
        self.config = config
        self.reset()
    
    def reset(self):
        """重置状态"""
        self.capital = self.config.INITIAL_CAPITAL
        self.initial_capital = self.config.INITIAL_CAPITAL
        self.trades = []
        self.daily_equity = []
    
    def generate_trades(self):
        """生成交易序列"""
        all_trades = []
        
        # 为每个品种生成交易
        for idx, row in self.variety_data.iterrows():
            variety = row['variety']
            exchange = row['exchange']
            total_signals = int(row['total_oversold_signals'])
            avg_rebound = row[rebound_key]
            total_bars = int(row['total_bars'])
            
            # 计算年限和频率
            actual_years = total_bars / 240 / 365.25
            signals_per_year = total_signals / actual_years if actual_years > 0 else 0
            
            # 计算可执行交易数
            signals_in_backtest = min(
                signals_per_year * self.config.BACKTEST_YEARS,
                self.config.BACKTEST_YEARS * 240 * self.config.MAX_TRADES_PER_DAY
            )
            executable_trades = int(signals_in_backtest * self.config.EXECUTION_RATE)
            
            if executable_trades == 0:
                continue
            
            # 计算期望收益和标准差
            single_return = TheoreticalCalculator.calculate_single_trade_return(
                avg_rebound, self.config
            )
            return_std = abs(single_return) * 1.2  # 标准差为期望的1.2倍
            
            # 生成交易时间
            start_date = datetime(2020, 1, 1)
            for i in range(executable_trades):
                # 随机日期
                days_offset = np.random.uniform(0, self.config.BACKTEST_YEARS * 365)
                trade_date = start_date + timedelta(days=days_offset)
                
                # 生成收益率（正态分布）
                trade_return = np.random.normal(single_return, return_std)
                # 限制范围
                trade_return = np.clip(trade_return, -0.01, 0.03)
                
                all_trades.append({
                    'date': trade_date,
                    'variety': variety,
                    'exchange': exchange,
                    'expected_return': single_return,
                    'actual_return': trade_return
                })
        
        # 按日期排序
        trades_df = pd.DataFrame(all_trades)
        trades_df = trades_df.sort_values('date').reset_index(drop=True)
        
        return trades_df
    
    def execute_trades(self, trade_schedule):
        """执行交易"""
        daily_count = {}
        
        for idx, row in trade_schedule.iterrows():
            date_str = row['date'].strftime('%Y-%m-%d')
            
            # 单日交易限制
            if date_str not in daily_count:
                daily_count[date_str] = 0
            
            if daily_count[date_str] >= self.config.MAX_TRADES_PER_DAY:
                continue
            
            # 计算仓位和盈亏
            position_size = self.capital * self.config.POSITION_RATIO
            pnl = position_size * row['actual_return']
            
            # 更新资金
            self.capital += pnl
            
            # 记录
            self.trades.append({
                'date': row['date'],
                'variety': row['variety'],
                'return_pct': row['actual_return'] * 100,
                'pnl': pnl,
                'capital': self.capital
            })
            
            daily_count[date_str] += 1
            
            # 记录资金曲线
            if idx % 100 == 0:
                self.daily_equity.append({
                    'date': row['date'],
                    'equity': self.capital
                })
    
    def run(self):
        """运行回测"""
        self.reset()
        trade_schedule = self.generate_trades()
        self.execute_trades(trade_schedule)
        return self.analyze_results()
    
    def analyze_results(self):
        """分析结果"""
        if len(self.trades) == 0:
            return None
        
        trades_df = pd.DataFrame(self.trades)
        
        # 基础统计
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        win_rate = winning_trades / total_trades * 100
        
        # 收益统计
        total_return_pct = (self.capital - self.initial_capital) / self.initial_capital * 100
        
        # 年化收益
        years = self.config.BACKTEST_YEARS
        annualized_return = ((self.capital / self.initial_capital) ** (1/years) - 1) * 100
        
        # 最大回撤
        equity_df = pd.DataFrame(self.daily_equity)
        if len(equity_df) > 0:
            equity_df['max_equity'] = equity_df['equity'].expanding().max()
            equity_df['drawdown'] = (equity_df['equity'] - equity_df['max_equity']) / equity_df['max_equity'] * 100
            max_drawdown = equity_df['drawdown'].min()
        else:
            max_drawdown = 0
        
        return {
            'final_capital': self.capital,
            'total_return_pct': total_return_pct,
            'annualized_return': annualized_return,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'win_rate': win_rate,
            'max_drawdown': max_drawdown,
            'trades_per_year': total_trades / years
        }

# ==================== 主程序 ====================

def main():
    """主程序"""
    print("=" * 80)
    print(" " * 20 + "期货超跌反弹策略 - 完整回测计算")
    print("=" * 80)
    print()
    
    # 加载数据
    print("加载数据...")
    variety_df = pd.read_csv('/root/private_data/data/mrx/wjj/futures/20251112_1分钟线研究日内超跌反弹/futures_analysis_results/variety_summary.csv')
    print(f"✓ 已加载 {len(variety_df)} 个品种数据\n")
    
    # 显示参数
    print("【共同参数】")
    print("-" * 80)
    print(f"初始资金:         ¥{Config.INITIAL_CAPITAL:,}")
    print(f"回测年限:         {Config.BACKTEST_YEARS} 年")
    print(f"单次仓位:         {Config.POSITION_RATIO*100:.0f}%")
    print(f"手续费率:         {Config.COMMISSION_RATE*100:.2f}%")
    print(f"滑点损失:         反弹的{Config.SLIPPAGE_PCT*100:.0f}%")
    print(f"信号执行率:       {Config.EXECUTION_RATE*100:.0f}%")
    print(f"反弹折扣:         {Config.REBOUND_DISCOUNT*100:.0f}%")
    print(f"单日交易限制:     {Config.MAX_TRADES_PER_DAY} 笔")
    print()
    
    # ========== 方法1: 理论计算 ==========
    results_df, theoretical_return = TheoreticalCalculator.run_calculation(
        variety_df, Config
    )
    
    # ========== 方法2: 蒙特卡洛模拟 ==========
    print("=" * 80)
    print("方法2: 蒙特卡洛模拟（实际回测）")
    print("=" * 80)
    print()
    
    print("运行5次模拟取平均值...")
    print()
    
    mc_results = []
    for i in range(5):
        backtest = MonteCarloBacktest(variety_df, Config)
        result = backtest.run()
        if result:
            mc_results.append(result)
            print(f"第{i+1}次: 年化收益={result['annualized_return']:.2f}%, "
                  f"胜率={result['win_rate']:.1f}%, "
                  f"交易={result['total_trades']}笔")
    
    # 计算平均
    avg_annual_return = np.mean([r['annualized_return'] for r in mc_results])
    avg_win_rate = np.mean([r['win_rate'] for r in mc_results])
    avg_trades = np.mean([r['total_trades'] for r in mc_results])
    avg_max_dd = np.mean([r['max_drawdown'] for r in mc_results])
    std_annual_return = np.std([r['annualized_return'] for r in mc_results])
    
    print()
    print("【蒙特卡洛平均结果】")
    print("-" * 80)
    print(f"平均年化收益率:           {avg_annual_return:.2f}% ± {std_annual_return:.2f}%")
    print(f"平均实际交易次数:         {avg_trades:.0f} 笔")
    print(f"平均年交易次数:           {avg_trades/Config.BACKTEST_YEARS:.0f} 笔")
    print(f"平均胜率:                 {avg_win_rate:.2f}%")
    print(f"平均最大回撤:             {avg_max_dd:.2f}%")
    print()
    
    # ========== 对比总结 ==========
    print("=" * 80)
    print("两种方法对比总结")
    print("=" * 80)
    print()
    
    print("┌" + "─" * 78 + "┐")
    print("│" + " " * 25 + "方法1: 理论计算" + " " * 40 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│  年化收益率:     {theoretical_return:>8.2f}%                                              │")
    print(f"│  计算方式:       复利公式 (1 + r)^n                                      │")
    print(f"│  假设:           每次都获得平均收益                                      │")
    print(f"│  优点:           简单直观，基于统计数据                                  │")
    print(f"│  缺点:           过于理想化，忽略亏损                                    │")
    print("└" + "─" * 78 + "┘")
    print()
    
    print("┌" + "─" * 78 + "┐")
    print("│" + " " * 23 + "方法2: 蒙特卡洛模拟" + " " * 37 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│  年化收益率:     {avg_annual_return:>8.2f}% ± {std_annual_return:.2f}%                                       │")
    print(f"│  计算方式:       逐笔交易模拟                                            │")
    print(f"│  假设:           收益服从正态分布，有涨有跌                              │")
    print(f"│  优点:           更接近实盘，考虑波动                                    │")
    print(f"│  缺点:           保守，可能低估收益                                      │")
    print("└" + "─" * 78 + "┘")
    print()
    
    print("【差异分析】")
    print("-" * 80)
    diff = theoretical_return - avg_annual_return
    print(f"年化收益率差异:           {diff:.2f}%")
    print(f"差异百分比:               {diff/theoretical_return*100:.1f}%")
    print()
    
    print("【合理预期】")
    print("-" * 80)
    print(f"理论上限:                 {theoretical_return:.2f}%")
    print(f"保守下限:                 {avg_annual_return:.2f}%")
    print(f"合理区间:                 {avg_annual_return:.0f}% - {(theoretical_return+avg_annual_return)/2:.0f}%")
    print(f"推荐目标:                 20% - 30%")
    print()
    
    # ========== 投资情景 ==========
    print("=" * 80)
    print("投资情景对比（初始¥100,000）")
    print("=" * 80)
    print()
    
    print(f"{'年份':<6} {'理论计算('+str(theoretical_return)[:5]+'%)':<20} {'蒙特卡洛('+str(avg_annual_return)[:5]+'%)':<20} {'差异':<15}")
    print("-" * 80)
    
    initial = Config.INITIAL_CAPITAL
    for year in [1, 2, 3, 5, 10]:
        theoretical_final = initial * (1 + theoretical_return/100) ** year
        mc_final = initial * (1 + avg_annual_return/100) ** year
        diff = theoretical_final - mc_final
        
        print(f"{year}年    ¥{theoretical_final:>13,.0f}      "
              f"¥{mc_final:>13,.0f}      "
              f"¥{diff:>11,.0f}")
    
    print()
    print("=" * 80)
    
    # ========== 保存结果 ==========
    print("\n保存详细数据...")
    
    # 保存理论计算结果
    results_df.to_csv('./test_outputs/理论计算结果.csv', 
                      index=False, encoding='utf-8-sig')
    print("✓ 理论计算结果: ./test_outputs/理论计算结果.csv")
    
    # 保存蒙特卡洛最后一次的交易记录
    if mc_results:
        last_backtest = MonteCarloBacktest(variety_df, Config)
        last_result = last_backtest.run()
        trades_df = pd.DataFrame(last_backtest.trades)
        trades_df.to_csv('./test_outputs/蒙特卡洛交易记录.csv',
                        index=False, encoding='utf-8-sig')
        print("✓ 蒙特卡洛交易记录: ./test_outputs/蒙特卡洛交易记录.csv")
    
    # 生成对比报告
    with open('./test_outputs/计算方法对比报告.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("期货超跌反弹策略 - 两种计算方法对比\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("【方法1: 理论计算（分析报告方法）】\n")
        f.write("-" * 80 + "\n")
        f.write(f"年化收益率:    {theoretical_return:.2f}%\n")
        f.write(f"计算方式:      复利公式\n")
        f.write(f"适用场景:      快速估算、理论分析\n\n")
        
        f.write("【方法2: 蒙特卡洛模拟（实际回测）】\n")
        f.write("-" * 80 + "\n")
        f.write(f"年化收益率:    {avg_annual_return:.2f}% ± {std_annual_return:.2f}%\n")
        f.write(f"计算方式:      逐笔交易模拟\n")
        f.write(f"适用场景:      策略验证、风险评估\n\n")
        
        f.write("【推荐】\n")
        f.write("-" * 80 + "\n")
        f.write(f"建议实盘目标:  20% - 30% 年化收益率\n")
        f.write(f"风险提示:      期货高杠杆，严控风险\n")
    
    print("✓ 对比报告: ./test_outputs/计算方法对比报告.txt")
    print()
    print("=" * 80)
    print("计算完成！")
    print("=" * 80)

if __name__ == '__main__':
    main()