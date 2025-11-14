#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
期货超跌反弹策略 - 修正版回测计算
基于实时可执行的交易信号进行回测

主要改进：
1. 使用实际交易信号而非全局最优点
2. 考虑信号的分布和频率
3. 更真实的收益计算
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
    EXECUTION_RATE = 0.40     # 信号执行率40%（考虑错过、技术问题等）
    REBOUND_DISCOUNT = 0.90   # 反弹折扣90%（修正版更接近实际）
    
    # 交易限制
    MAX_TRADES_PER_DAY = 2
    BACKTEST_YEARS = 5
    
    # 风险控制（新增）
    STOP_LOSS = -0.005        # 止损0.5%
    MIN_WIN_RATE = 0.45       # 最低胜率要求45%
    
    # 反弹时间选择
    rebound_key = "avg_rebound_5min"  # 使用5分钟反弹

# ==================== 真实回测计算器 ====================

class RealisticBacktester:
    """基于实际信号的回测器"""
    
    def __init__(self, variety_data, config=Config):
        self.variety_data = variety_data
        self.config = config
        self.trades = []
        
    def calculate_single_trade_return(self, avg_rebound_pct, win_rate):
        """
        计算考虑胜率的单次交易期望收益
        
        参数:
            avg_rebound_pct: 平均反弹百分比
            win_rate: 胜率（0-1）
        """
        # 应用反弹折扣
        effective_rebound_pct = avg_rebound_pct * self.config.REBOUND_DISCOUNT
        
        # 扣除滑点
        after_slippage_pct = effective_rebound_pct * (1 - self.config.SLIPPAGE_PCT)
        
        # 转换为小数
        gross_return = after_slippage_pct / 100
        
        # 扣除手续费
        win_return = gross_return - self.config.COMMISSION_RATE
        
        # 计算期望收益（考虑胜率）
        loss_return = self.config.STOP_LOSS - self.config.COMMISSION_RATE
        expected_return = win_rate * win_return + (1 - win_rate) * loss_return
        
        # 应用仓位比例
        position_return = expected_return * self.config.POSITION_RATIO
        
        return position_return, win_return, loss_return
    
    def analyze_variety(self, row):
        """分析单个品种"""
        variety = row['variety']
        exchange = row['exchange']
        
        # 获取关键数据
        total_signals = int(row.get('total_signals', row.get('total_oversold_signals', 0)))
        avg_rebound = row.get('avg_rebound_5min', row.get('avg_rebound_10min', 0))
        win_rate = row.get('overall_win_rate_5min', row.get('win_rate_5min', 50)) / 100
        total_bars = int(row['total_bars'])
        
        # 如果胜率太低，跳过
        if win_rate < self.config.MIN_WIN_RATE:
            return None
        
        # 计算实际年限
        actual_years = total_bars / (240 * 365.25)  # 1分钟K线，每天240根
        
        # 信号频率
        signals_per_year = total_signals / actual_years if actual_years > 0 else 0
        
        # 限制在合理范围
        max_trades_per_year = 240 * self.config.MAX_TRADES_PER_DAY
        signals_in_backtest = min(
            signals_per_year * self.config.BACKTEST_YEARS,
            self.config.BACKTEST_YEARS * max_trades_per_year
        )
        
        # 可执行交易
        executable_trades = int(signals_in_backtest * self.config.EXECUTION_RATE)
        trades_per_year = executable_trades / self.config.BACKTEST_YEARS if self.config.BACKTEST_YEARS > 0 else 0
        
        # 计算收益
        position_return, win_return, loss_return = self.calculate_single_trade_return(
            avg_rebound, win_rate
        )
        
        # 年化收益（简单计算）
        annual_return_simple = position_return * trades_per_year * 100
        
        # 年化收益（复利计算）
        if trades_per_year > 0:
            total_trades = trades_per_year * self.config.BACKTEST_YEARS
            total_return = (1 + position_return) ** total_trades - 1
            annual_return_compound = ((1 + total_return) ** (1/self.config.BACKTEST_YEARS) - 1) * 100
        else:
            annual_return_compound = 0
        
        return {
            'exchange': exchange,
            'variety': variety,
            'total_signals': total_signals,
            'avg_rebound_pct': avg_rebound,
            'win_rate': win_rate * 100,
            'single_trade_expected': position_return * 100,
            'win_return': win_return * 100,
            'loss_return': loss_return * 100,
            'trades_per_year': trades_per_year,
            'executable_trades': executable_trades,
            'annual_return_simple': annual_return_simple,
            'annual_return_compound': annual_return_compound
        }
    
    def run_analysis(self):
        """运行完整分析"""
        print("=" * 80)
        print("修正版回测分析")
        print("=" * 80)
        print()
        
        results = []
        
        for idx, row in self.variety_data.iterrows():
            result = self.analyze_variety(row)
            if result:
                results.append(result)
        
        if not results:
            print("没有符合条件的品种")
            return None, 0
        
        results_df = pd.DataFrame(results)
        
        # 过滤掉负收益的品种
        profitable_df = results_df[results_df['annual_return_compound'] > 0]
        
        if len(profitable_df) == 0:
            print("没有正收益的品种")
            return results_df, 0
        
        # 计算加权平均
        total_trades = profitable_df['executable_trades'].sum()
        if total_trades > 0:
            weighted_return = (
                (profitable_df['annual_return_compound'] * profitable_df['executable_trades']).sum()
                / total_trades
            )
        else:
            weighted_return = 0
        
        # 显示结果
        print("【品种分析结果】")
        print("-" * 80)
        print(f"{'品种':<6} {'交易所':<8} {'信号数':<10} {'胜率':<8} {'年交易':<10} {'年化收益':<12}")
        print("-" * 80)
        
        for _, row in profitable_df.iterrows():
            print(f"{row['variety']:<6} {row['exchange']:<8} "
                  f"{row['total_signals']:>8.0f}  "
                  f"{row['win_rate']:>6.1f}%  "
                  f"{row['trades_per_year']:>8.0f}笔  "
                  f"{row['annual_return_compound']:>10.2f}%")
        
        print()
        print("【汇总统计】")
        print("-" * 80)
        print(f"分析品种数:               {len(results)} 个")
        print(f"盈利品种数:               {len(profitable_df)} 个")
        print(f"总可执行交易:             {total_trades:.0f} 笔")
        print(f"年均交易次数:             {total_trades/self.config.BACKTEST_YEARS:.0f} 笔")
        print(f"平均胜率:                 {profitable_df['win_rate'].mean():.1f}%")
        print(f"**加权年化收益率:         {weighted_return:.2f}%**")
        print()
        
        return results_df, weighted_return

# ==================== 蒙特卡洛模拟（改进版） ====================

class ImprovedMonteCarloSimulator:
    """改进的蒙特卡洛模拟器"""
    
    def __init__(self, results_df, config=Config):
        self.results_df = results_df
        self.config = config
        self.capital_history = []
        
    def generate_trade_sequence(self):
        """生成交易序列"""
        all_trades = []
        
        for _, row in self.results_df.iterrows():
            if row['annual_return_compound'] <= 0:
                continue
            
            variety = row['variety']
            trades_count = int(row['executable_trades'])
            win_rate = row['win_rate'] / 100
            win_return = row['win_return'] / 100
            loss_return = row['loss_return'] / 100
            
            for i in range(trades_count):
                # 随机时间
                trade_day = np.random.randint(0, self.config.BACKTEST_YEARS * 240)
                
                # 根据胜率决定盈亏
                is_win = np.random.random() < win_rate
                
                if is_win:
                    # 赢的交易，加入随机性
                    actual_return = win_return * np.random.uniform(0.5, 1.5)
                else:
                    # 输的交易
                    actual_return = loss_return * np.random.uniform(0.8, 1.2)
                
                all_trades.append({
                    'day': trade_day,
                    'variety': variety,
                    'return': actual_return,
                    'is_win': is_win
                })
        
        # 按时间排序
        all_trades.sort(key=lambda x: x['day'])
        return all_trades
    
    def simulate(self, num_simulations=100):
        """运行多次模拟"""
        results = []
        
        for sim in range(num_simulations):
            capital = self.config.INITIAL_CAPITAL
            trades = self.generate_trade_sequence()
            
            # 限制每日交易
            daily_trades = {}
            executed_trades = 0
            wins = 0
            
            for trade in trades:
                day = trade['day']
                if day not in daily_trades:
                    daily_trades[day] = 0
                
                if daily_trades[day] >= self.config.MAX_TRADES_PER_DAY:
                    continue
                
                # 执行交易
                position = capital * self.config.POSITION_RATIO
                pnl = position * trade['return']
                capital += pnl
                
                daily_trades[day] += 1
                executed_trades += 1
                if trade['is_win']:
                    wins += 1
            
            # 计算结果
            total_return = (capital - self.config.INITIAL_CAPITAL) / self.config.INITIAL_CAPITAL
            annual_return = ((capital / self.config.INITIAL_CAPITAL) ** (1/self.config.BACKTEST_YEARS) - 1) * 100
            actual_win_rate = wins / executed_trades * 100 if executed_trades > 0 else 0
            
            results.append({
                'simulation': sim + 1,
                'final_capital': capital,
                'total_return': total_return * 100,
                'annual_return': annual_return,
                'executed_trades': executed_trades,
                'win_rate': actual_win_rate
            })
        
        return pd.DataFrame(results)

# ==================== 主程序 ====================

def main():
    """主程序"""
    print("=" * 80)
    print(" " * 20 + "期货超跌反弹策略 - 修正版回测")
    print("=" * 80)
    print()
    
    # 尝试加载修正版数据
    try:
        # 首选：修正版品种汇总
        variety_df = pd.read_csv('./futures_analysis_results_fixed/variety_summary.csv')
        print("✓ 已加载修正版分析数据")
    except:
        try:
            # 备选：原版数据
            variety_df = pd.read_csv('/root/private_data/data/mrx/wjj/futures/20251112_1分钟线研究日内超跌反弹/futures_analysis_results/variety_summary.csv')
            print("⚠ 使用原版数据（建议先运行修正版分析脚本）")
        except:
            print("❌ 无法加载数据，请先运行分析脚本")
            return
    
    print(f"✓ 已加载 {len(variety_df)} 个品种数据\n")
    
    # 显示配置
    print("【策略配置】")
    print("-" * 80)
    print(f"初始资金:         ¥{Config.INITIAL_CAPITAL:,}")
    print(f"回测年限:         {Config.BACKTEST_YEARS} 年")
    print(f"单次仓位:         {Config.POSITION_RATIO*100:.0f}%")
    print(f"手续费率:         {Config.COMMISSION_RATE*100:.2f}%")
    print(f"滑点损失:         反弹的{Config.SLIPPAGE_PCT*100:.0f}%")
    print(f"信号执行率:       {Config.EXECUTION_RATE*100:.0f}%")
    print(f"反弹折扣:         {Config.REBOUND_DISCOUNT*100:.0f}%")
    print(f"止损设置:         {Config.STOP_LOSS*100:.1f}%")
    print(f"最低胜率要求:     {Config.MIN_WIN_RATE*100:.0f}%")
    print(f"单日交易限制:     {Config.MAX_TRADES_PER_DAY} 笔")
    print()
    
    # ========== 真实回测分析 ==========
    backtester = RealisticBacktester(variety_df, Config)
    results_df, weighted_return = backtester.run_analysis()
    
    if results_df is None or len(results_df) == 0:
        print("没有可分析的结果")
        return
    
    # ========== 蒙特卡洛模拟 ==========
    profitable_results = results_df[results_df['annual_return_compound'] > 0]
    
    if len(profitable_results) > 0:
        print("=" * 80)
        print("蒙特卡洛模拟（100次）")
        print("=" * 80)
        print()
        
        simulator = ImprovedMonteCarloSimulator(profitable_results, Config)
        sim_results = simulator.simulate(100)
        
        print("【模拟结果统计】")
        print("-" * 80)
        print(f"平均年化收益:     {sim_results['annual_return'].mean():.2f}%")
        print(f"收益标准差:       {sim_results['annual_return'].std():.2f}%")
        print(f"最高年化收益:     {sim_results['annual_return'].max():.2f}%")
        print(f"最低年化收益:     {sim_results['annual_return'].min():.2f}%")
        print(f"25%分位数:        {sim_results['annual_return'].quantile(0.25):.2f}%")
        print(f"50%分位数(中位):  {sim_results['annual_return'].median():.2f}%")
        print(f"75%分位数:        {sim_results['annual_return'].quantile(0.75):.2f}%")
        print(f"盈利概率:         {len(sim_results[sim_results['annual_return'] > 0]) / len(sim_results) * 100:.1f}%")
        print()
    
    # ========== 风险评估 ==========
    print("=" * 80)
    print("风险评估")
    print("=" * 80)
    print()
    
    print("【收益预期】")
    print("-" * 80)
    print(f"保守估计(25%分位):    {sim_results['annual_return'].quantile(0.25):.2f}%")
    print(f"合理预期(中位数):     {sim_results['annual_return'].median():.2f}%")
    print(f"乐观估计(75%分位):    {sim_results['annual_return'].quantile(0.75):.2f}%")
    print()
    
    print("【注意事项】")
    print("-" * 80)
    print("1. 实际交易可能面临更多不可控因素")
    print("2. 历史表现不代表未来收益")
    print("3. 建议设置严格的风控措施")
    print("4. 初期使用小仓位测试策略有效性")
    print("5. 关注品种流动性和滑点影响")
    print()
    
    # ========== 保存结果 ==========
    print("保存分析结果...")
    
    # 保存详细结果
    results_df.to_csv('./修正版回测结果.csv', index=False, encoding='utf-8-sig')
    print("✓ 详细结果: ./修正版回测结果.csv")
    
    # 保存模拟结果
    if len(profitable_results) > 0:
        sim_results.to_csv('./蒙特卡洛模拟结果.csv', index=False, encoding='utf-8-sig')
        print("✓ 模拟结果: ./蒙特卡洛模拟结果.csv")
    
    # 生成总结报告
    with open('./修正版策略报告.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("期货超跌反弹策略 - 修正版总结报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("【策略改进】\n")
        f.write("-" * 40 + "\n")
        f.write("• 使用实时可执行的交易信号\n")
        f.write("• 考虑胜率和止损\n")
        f.write("• 更真实的收益预期\n\n")
        
        f.write("【回测结果】\n")
        f.write("-" * 40 + "\n")
        f.write(f"加权年化收益率: {weighted_return:.2f}%\n")
        f.write(f"蒙特卡洛平均: {sim_results['annual_return'].mean():.2f}%\n")
        f.write(f"收益中位数: {sim_results['annual_return'].median():.2f}%\n\n")
        
        f.write("【风险提示】\n")
        f.write("-" * 40 + "\n")
        f.write("本策略基于历史数据回测，实盘效果可能有差异。\n")
        f.write("期货交易具有高风险，请谨慎决策。\n")
    
    print("✓ 策略报告: ./修正版策略报告.txt")
    print()
    print("=" * 80)
    print("修正版回测完成！")
    print("=" * 80)

if __name__ == '__main__':
    main()