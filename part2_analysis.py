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
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)

# Đọc dữ liệu
df = pd.read_csv('credit_card_data.csv')

print("=" * 80)
print("PHẦN II - PHÂN TÍCH CHI TIẾT & TRỰC QUAN")
print("=" * 80)

# =============================================================================
# CÂU 5: Vẽ biểu đồ cột so sánh doanh thu trung bình (MonthlySpending) giữa 4 loại thẻ
# =============================================================================
print("\nCÂU 5: BIỂU ĐỒ CỘT SO SÁNH CHI TIÊU THEO LOẠI THẺ")
print("-" * 60)

# Tính chi tiêu trung bình theo loại thẻ (chỉ khách hàng đã kích hoạt)
cardtype_spending = df[df['MonthlySpending'] > 0].groupby('CardType')['MonthlySpending'].agg([
    'mean', 'median', 'std', 'count'
]).round(0)

cardtype_spending.columns = ['Mean_Spending', 'Median_Spending', 'Std_Spending', 'Customer_Count']
cardtype_spending = cardtype_spending.sort_values('Mean_Spending', ascending=False)

print("Bảng thống kê chi tiêu theo loại thẻ:")
print(cardtype_spending)

# Vẽ biểu đồ cột
plt.figure(figsize=(10, 6))
bars = plt.bar(cardtype_spending.index, cardtype_spending['Mean_Spending'], 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])

# Thêm giá trị lên cột
for i, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 50,
             f'{height:,.0f}', ha='center', va='bottom', fontweight='bold')

plt.title('Chi Tiêu Trung Bình Hàng Tháng Theo Loại Thẻ', fontsize=16, fontweight='bold')
plt.xlabel('Loại Thẻ', fontsize=12)
plt.ylabel('Chi Tiêu Trung Bình (VND)', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('cardtype_spending_chart.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nGiải thích kết quả:")
print(f"- Loại thẻ có chi tiêu cao nhất: {cardtype_spending.index[0]} với {cardtype_spending.iloc[0]['Mean_Spending']:,.0f} VND")
print(f"- Loại thẻ có chi tiêu thấp nhất: {cardtype_spending.index[-1]} với {cardtype_spending.iloc[-1]['Mean_Spending']:,.0f} VND")
print(f"- Chênh lệch: {cardtype_spending.iloc[0]['Mean_Spending'] - cardtype_spending.iloc[-1]['Mean_Spending']:,.0f} VND")

# =============================================================================
# CÂU 6: Phân tích mối tương quan giữa CreditLimit và MonthlySpending
# =============================================================================
print("\nCÂU 6: PHÂN TÍCH TƯƠNG QUAN CREDITLIMIT VÀ MONTHLYSPENDING")
print("-" * 60)

# Tính hệ số tương quan
correlation = df[df['MonthlySpending'] > 0][['CreditLimit', 'MonthlySpending']].corr().iloc[0, 1]
print(f"Hệ số tương quan giữa CreditLimit và MonthlySpending: {correlation:.4f}")

# Vẽ scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(df[df['MonthlySpending'] > 0]['CreditLimit'], 
           df[df['MonthlySpending'] > 0]['MonthlySpending'], 
           alpha=0.6, s=30)

# Thêm đường hồi quy
z = np.polyfit(df[df['MonthlySpending'] > 0]['CreditLimit'], 
               df[df['MonthlySpending'] > 0]['MonthlySpending'], 1)
p = np.poly1d(z)
plt.plot(df[df['MonthlySpending'] > 0]['CreditLimit'], 
         p(df[df['MonthlySpending'] > 0]['CreditLimit']), 
         "r--", alpha=0.8, linewidth=2)

plt.title('Mối Tương Quan Giữa Hạn Mức Tín Dụng và Chi Tiêu Hàng Tháng', fontsize=16, fontweight='bold')
plt.xlabel('Hạn Mức Tín Dụng (VND)', fontsize=12)
plt.ylabel('Chi Tiêu Hàng Tháng (VND)', fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('credit_limit_spending_correlation.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nNhận xét:")
if correlation > 0.5:
    print("- Có mối tương quan mạnh dương: Hạn mức tín dụng cao dẫn đến chi tiêu cao")
elif correlation > 0.3:
    print("- Có mối tương quan vừa phải: Hạn mức tín dụng có ảnh hưởng đến chi tiêu")
else:
    print("- Mối tương quan yếu: Hạn mức tín dụng không ảnh hưởng nhiều đến chi tiêu")

# =============================================================================
# CÂU 7: Top 5 khách hàng có chi tiêu cao nhất và kiểm tra tỷ lệ nợ xấu
# =============================================================================
print("\nCÂU 7: TOP 5 KHÁCH HÀNG CHI TIÊU CAO NHẤT VÀ TỶ LỆ NỢ XẤU")
print("-" * 60)

# Lấy top 5 khách hàng chi tiêu cao nhất
top5_customers = df[df['MonthlySpending'] > 0].nlargest(5, 'MonthlySpending')[
    ['CustomerID', 'CardType', 'CreditLimit', 'MonthlySpending', 'Income', 'DelinquencyFlag', 'LatePaymentDays']
]

print("Top 5 khách hàng có chi tiêu cao nhất:")
print(top5_customers)

# Tính tỷ lệ nợ xấu trong top 5
top5_delinquency_rate = (top5_customers['DelinquencyFlag'] == 'Yes').sum() / len(top5_customers) * 100
print(f"\nTỷ lệ nợ xấu trong top 5 khách hàng chi tiêu cao: {top5_delinquency_rate:.1f}%")

# So sánh với tỷ lệ nợ xấu tổng thể
overall_delinquency_rate = (df[df['MonthlySpending'] > 0]['DelinquencyFlag'] == 'Yes').sum() / len(df[df['MonthlySpending'] > 0]) * 100
print(f"Tỷ lệ nợ xấu tổng thể: {overall_delinquency_rate:.1f}%")

if top5_delinquency_rate > overall_delinquency_rate:
    print("→ Nhóm khách hàng chi tiêu cao có tỷ lệ nợ xấu CAO HƠN mức trung bình")
else:
    print("→ Nhóm khách hàng chi tiêu cao có tỷ lệ nợ xấu THẤP HƠN mức trung bình")

# =============================================================================
# CÂU 8: Phân tích mối quan hệ giữa Income và DelinquencyFlag
# =============================================================================
print("\nCÂU 8: PHÂN TÍCH MỐI QUAN HỆ GIỮA INCOME VÀ DELINQUENCYFLAG")
print("-" * 60)

# Phân tích thu nhập theo tình trạng nợ xấu
income_analysis = df[df['MonthlySpending'] > 0].groupby('DelinquencyFlag')['Income'].agg([
    'mean', 'median', 'std', 'count'
]).round(0)

income_analysis.columns = ['Mean_Income', 'Median_Income', 'Std_Income', 'Customer_Count']
print("Bảng thống kê thu nhập theo tình trạng nợ xấu:")
print(income_analysis)

# Vẽ boxplot
plt.figure(figsize=(10, 6))
df[df['MonthlySpending'] > 0].boxplot(column='Income', by='DelinquencyFlag', ax=plt.gca())
plt.title('Phân Phối Thu Nhập Theo Tình Trạng Nợ Xấu', fontsize=16, fontweight='bold')
plt.xlabel('Tình Trạng Nợ Xấu', fontsize=12)
plt.ylabel('Thu Nhập (VND)', fontsize=12)
plt.suptitle('')  # Xóa title mặc định
plt.tight_layout()
plt.savefig('income_delinquency_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Phân tích chi tiết
no_delinquency_income = df[(df['MonthlySpending'] > 0) & (df['DelinquencyFlag'] == 'No')]['Income'].mean()
yes_delinquency_income = df[(df['MonthlySpending'] > 0) & (df['DelinquencyFlag'] == 'Yes')]['Income'].mean()

print(f"\nPhân tích chi tiết:")
print(f"- Thu nhập trung bình khách hàng KHÔNG nợ xấu: {no_delinquency_income:,.0f} VND")
print(f"- Thu nhập trung bình khách hàng CÓ nợ xấu: {yes_delinquency_income:,.0f} VND")
print(f"- Chênh lệch: {no_delinquency_income - yes_delinquency_income:,.0f} VND")

if yes_delinquency_income < no_delinquency_income:
    print("→ KẾT LUẬN: Khách hàng thu nhập thấp có xu hướng nợ xấu cao hơn")
else:
    print("→ KẾT LUẬN: Khách hàng thu nhập cao có xu hướng nợ xấu cao hơn")

# Phân tích theo nhóm thu nhập
df['Income_Group'] = pd.cut(df['Income'], bins=3, labels=['Thấp', 'Trung bình', 'Cao'])
income_group_delinquency = df[df['MonthlySpending'] > 0].groupby('Income_Group')['DelinquencyFlag'].apply(
    lambda x: (x == 'Yes').sum() / len(x) * 100
).round(2)

print(f"\nTỷ lệ nợ xấu theo nhóm thu nhập:")
print(income_group_delinquency)

print("\n" + "=" * 80)
print("KẾT THÚC PHẦN II - PHÂN TÍCH CHI TIẾT & TRỰC QUAN")
print("=" * 80)
