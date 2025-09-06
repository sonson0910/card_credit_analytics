import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Thiết lập style cho biểu đồ
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Đọc dữ liệu
df = pd.read_csv('credit_card_data.csv')

print("=" * 80)
print("PHẦN I - PHÂN TÍCH TỔNG QUAN")
print("=" * 80)

# =============================================================================
# CÂU 1: Tính số lượng khách hàng kích hoạt thẻ và khách hàng chưa kích hoạt thẻ
# =============================================================================
print("\nCÂU 1: SỐ LƯỢNG KHÁCH HÀNG KÍCH HOẠT VÀ CHƯA KÍCH HOẠT THẺ")
print("-" * 60)

# Khách hàng đã kích hoạt: có FirstTransactionDate hoặc MonthlySpending > 0
activated_customers = df[df['MonthlySpending'] > 0]
not_activated_customers = df[df['MonthlySpending'] == 0]

print(f"Số lượng khách hàng đã kích hoạt thẻ: {len(activated_customers):,}")
print(f"Số lượng khách hàng chưa kích hoạt thẻ: {len(not_activated_customers):,}")
print(f"Tổng số khách hàng: {len(df):,}")

# Tính tỷ lệ kích hoạt tổng thể
activation_rate = len(activated_customers) / len(df) * 100
print(f"Tỷ lệ kích hoạt tổng thể: {activation_rate:.2f}%")

# =============================================================================
# CÂU 2: Tính tỷ lệ kích hoạt thẻ trung bình của toàn bộ khách hàng và so sánh giữa 3 chiến dịch
# =============================================================================
print("\nCÂU 2: TỶ LỆ KÍCH HOẠT THẺ THEO CHIẾN DỊCH")
print("-" * 60)

# Tỷ lệ kích hoạt theo chiến dịch
campaign_activation = df.groupby('Campaign').agg({
    'CustomerID': 'count',
    'MonthlySpending': lambda x: (x > 0).sum()
}).rename(columns={'CustomerID': 'Total_Customers', 'MonthlySpending': 'Activated_Customers'})

campaign_activation['Activation_Rate'] = (campaign_activation['Activated_Customers'] / 
                                         campaign_activation['Total_Customers'] * 100).round(2)

print("Bảng tỷ lệ kích hoạt theo chiến dịch:")
print(campaign_activation)

# Tỷ lệ kích hoạt tổng thể
overall_activation_rate = df['MonthlySpending'].apply(lambda x: 1 if x > 0 else 0).mean() * 100
print(f"\nTỷ lệ kích hoạt tổng thể: {overall_activation_rate:.2f}%")

# =============================================================================
# CÂU 3: Xác định 3 khu vực có tổng chi tiêu (MonthlySpending) cao nhất
# =============================================================================
print("\nCÂU 3: TOP 3 KHU VỰC CÓ CHI TIÊU CAO NHẤT")
print("-" * 60)

# Tính tổng chi tiêu theo khu vực (chỉ tính khách hàng đã kích hoạt)
region_spending = df[df['MonthlySpending'] > 0].groupby('Region')['MonthlySpending'].agg([
    'sum', 'mean', 'count'
]).round(0)

region_spending.columns = ['Total_Spending', 'Avg_Spending', 'Customer_Count']
region_spending = region_spending.sort_values('Total_Spending', ascending=False)

print("Top 3 khu vực có tổng chi tiêu cao nhất:")
print(region_spending.head(3))

# Nhận xét sự khác biệt
print(f"\nNhận xét:")
print(f"- Khu vực có tổng chi tiêu cao nhất: {region_spending.index[0]} với {region_spending.iloc[0]['Total_Spending']:,.0f} VND")
print(f"- Khu vực có chi tiêu trung bình cao nhất: {region_spending.sort_values('Avg_Spending', ascending=False).index[0]}")
print(f"- Chênh lệch giữa khu vực cao nhất và thấp nhất: {region_spending.iloc[0]['Total_Spending'] - region_spending.iloc[-1]['Total_Spending']:,.0f} VND")

# =============================================================================
# CÂU 4: Tính tỷ lệ nợ xấu (DelinquencyFlag = Yes) cho từng loại thẻ
# =============================================================================
print("\nCÂU 4: TỶ LỆ NỢ XẤU THEO LOẠI THẺ")
print("-" * 60)

# Tính tỷ lệ nợ xấu theo loại thẻ (chỉ tính khách hàng đã kích hoạt)
cardtype_delinquency = df[df['MonthlySpending'] > 0].groupby('CardType').agg({
    'CustomerID': 'count',
    'DelinquencyFlag': lambda x: (x == 'Yes').sum()
}).rename(columns={'CustomerID': 'Total_Customers', 'DelinquencyFlag': 'Delinquent_Customers'})

cardtype_delinquency['Delinquency_Rate'] = (cardtype_delinquency['Delinquent_Customers'] / 
                                           cardtype_delinquency['Total_Customers'] * 100).round(2)

cardtype_delinquency = cardtype_delinquency.sort_values('Delinquency_Rate', ascending=False)

print("Bảng tỷ lệ nợ xấu theo loại thẻ:")
print(cardtype_delinquency)

# Xác định loại thẻ rủi ro cao nhất
highest_risk_card = cardtype_delinquency.index[0]
highest_risk_rate = cardtype_delinquency.iloc[0]['Delinquency_Rate']

print(f"\nLoại thẻ có rủi ro cao nhất: {highest_risk_card}")
print(f"Tỷ lệ nợ xấu: {highest_risk_rate}%")

# Phân tích thêm về LatePaymentDays
print(f"\nPhân tích chi tiết về LatePaymentDays:")
late_payment_analysis = df[df['DelinquencyFlag'] == 'Yes'].groupby('CardType')['LatePaymentDays'].agg([
    'mean', 'median', 'max'
]).round(1)
print(late_payment_analysis)

print("\n" + "=" * 80)
print("KẾT THÚC PHẦN I - PHÂN TÍCH TỔNG QUAN")
print("=" * 80)
