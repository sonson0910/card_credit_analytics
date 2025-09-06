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

print("=" * 100)
print("BÁO CÁO TỔNG HỢP - PHÂN TÍCH THẺ TÍN DỤNG VIETCAPITAL BANK")
print("=" * 100)
print("Business Analyst: [Tên của bạn]")
print("Ngày báo cáo:", datetime.now().strftime("%d/%m/%Y"))
print("=" * 100)

# =============================================================================
# TÓM TẮT EXECUTIVE
# =============================================================================
print("\n📊 TÓM TẮT EXECUTIVE")
print("-" * 50)

total_customers = len(df)
activated_customers = len(df[df['MonthlySpending'] > 0])
activation_rate = activated_customers / total_customers * 100
delinquency_rate = (df[df['MonthlySpending'] > 0]['DelinquencyFlag'] == 'Yes').sum() / len(df[df['MonthlySpending'] > 0]) * 100
avg_spending = df[df['MonthlySpending'] > 0]['MonthlySpending'].mean()
avg_credit_limit = df['CreditLimit'].mean()

print(f"• Tổng số khách hàng: {total_customers:,}")
print(f"• Tỷ lệ kích hoạt thẻ: {activation_rate:.1f}%")
print(f"• Tỷ lệ nợ xấu: {delinquency_rate:.1f}%")
print(f"• Chi tiêu trung bình: {avg_spending:,.0f} VND")
print(f"• Hạn mức tín dụng trung bình: {avg_credit_limit:,.0f} VND")

# =============================================================================
# PHẦN I - PHÂN TÍCH TỔNG QUAN
# =============================================================================
print("\n" + "=" * 100)
print("PHẦN I - PHÂN TÍCH TỔNG QUAN (25 phút)")
print("=" * 100)

print("\n🔍 CÂU 1: SỐ LƯỢNG KHÁCH HÀNG KÍCH HOẠT VÀ CHƯA KÍCH HOẠT THẺ")
print("-" * 70)
not_activated = total_customers - activated_customers
print(f"✅ Số khách hàng đã kích hoạt thẻ: {activated_customers:,}")
print(f"❌ Số khách hàng chưa kích hoạt thẻ: {not_activated:,}")
print(f"📈 Tỷ lệ kích hoạt tổng thể: {activation_rate:.2f}%")

print("\n🔍 CÂU 2: TỶ LỆ KÍCH HOẠT THẺ THEO CHIẾN DỊCH")
print("-" * 70)
campaign_activation = df.groupby('Campaign').agg({
    'CustomerID': 'count',
    'MonthlySpending': lambda x: (x > 0).sum()
}).rename(columns={'CustomerID': 'Total_Customers', 'MonthlySpending': 'Activated_Customers'})
campaign_activation['Activation_Rate'] = (campaign_activation['Activated_Customers'] / 
                                         campaign_activation['Total_Customers'] * 100).round(2)
print("Bảng tỷ lệ kích hoạt theo chiến dịch:")
print(campaign_activation)

print("\n🔍 CÂU 3: TOP 3 KHU VỰC CÓ CHI TIÊU CAO NHẤT")
print("-" * 70)
region_spending = df[df['MonthlySpending'] > 0].groupby('Region')['MonthlySpending'].agg([
    'sum', 'mean', 'count'
]).round(0)
region_spending.columns = ['Total_Spending', 'Avg_Spending', 'Customer_Count']
region_spending = region_spending.sort_values('Total_Spending', ascending=False)
print("Top 3 khu vực có tổng chi tiêu cao nhất:")
print(region_spending.head(3))

print("\n🔍 CÂU 4: TỶ LỆ NỢ XẤU THEO LOẠI THẺ")
print("-" * 70)
cardtype_delinquency = df[df['MonthlySpending'] > 0].groupby('CardType').agg({
    'CustomerID': 'count',
    'DelinquencyFlag': lambda x: (x == 'Yes').sum()
}).rename(columns={'CustomerID': 'Total_Customers', 'DelinquencyFlag': 'Delinquent_Customers'})
cardtype_delinquency['Delinquency_Rate'] = (cardtype_delinquency['Delinquent_Customers'] / 
                                           cardtype_delinquency['Total_Customers'] * 100).round(2)
cardtype_delinquency = cardtype_delinquency.sort_values('Delinquency_Rate', ascending=False)
print("Bảng tỷ lệ nợ xấu theo loại thẻ:")
print(cardtype_delinquency)

# =============================================================================
# PHẦN II - PHÂN TÍCH CHI TIẾT & TRỰC QUAN
# =============================================================================
print("\n" + "=" * 100)
print("PHẦN II - PHÂN TÍCH CHI TIẾT & TRỰC QUAN (35 phút)")
print("=" * 100)

print("\n📊 CÂU 5: BIỂU ĐỒ CỘT SO SÁNH CHI TIÊU THEO LOẠI THẺ")
print("-" * 70)
cardtype_spending = df[df['MonthlySpending'] > 0].groupby('CardType')['MonthlySpending'].agg([
    'mean', 'median', 'std', 'count'
]).round(0)
cardtype_spending.columns = ['Mean_Spending', 'Median_Spending', 'Std_Spending', 'Customer_Count']
cardtype_spending = cardtype_spending.sort_values('Mean_Spending', ascending=False)
print("Bảng thống kê chi tiêu theo loại thẻ:")
print(cardtype_spending)

print("\n📊 CÂU 6: PHÂN TÍCH TƯƠNG QUAN CREDITLIMIT VÀ MONTHLYSPENDING")
print("-" * 70)
correlation = df[df['MonthlySpending'] > 0][['CreditLimit', 'MonthlySpending']].corr().iloc[0, 1]
print(f"Hệ số tương quan: {correlation:.4f}")
if correlation > 0.5:
    print("→ Có mối tương quan mạnh dương: Hạn mức tín dụng cao dẫn đến chi tiêu cao")
elif correlation > 0.3:
    print("→ Có mối tương quan vừa phải: Hạn mức tín dụng có ảnh hưởng đến chi tiêu")
else:
    print("→ Mối tương quan yếu: Hạn mức tín dụng không ảnh hưởng nhiều đến chi tiêu")

print("\n📊 CÂU 7: TOP 5 KHÁCH HÀNG CHI TIÊU CAO NHẤT")
print("-" * 70)
top5_customers = df[df['MonthlySpending'] > 0].nlargest(5, 'MonthlySpending')[
    ['CustomerID', 'CardType', 'CreditLimit', 'MonthlySpending', 'Income', 'DelinquencyFlag']
]
print("Top 5 khách hàng có chi tiêu cao nhất:")
print(top5_customers)
top5_delinquency_rate = (top5_customers['DelinquencyFlag'] == 'Yes').sum() / len(top5_customers) * 100
print(f"\nTỷ lệ nợ xấu trong top 5: {top5_delinquency_rate:.1f}%")

print("\n📊 CÂU 8: PHÂN TÍCH MỐI QUAN HỆ INCOME VÀ DELINQUENCYFLAG")
print("-" * 70)
income_analysis = df[df['MonthlySpending'] > 0].groupby('DelinquencyFlag')['Income'].agg([
    'mean', 'median', 'std', 'count'
]).round(0)
income_analysis.columns = ['Mean_Income', 'Median_Income', 'Std_Income', 'Customer_Count']
print("Bảng thống kê thu nhập theo tình trạng nợ xấu:")
print(income_analysis)

# =============================================================================
# PHẦN III - ĐỀ XUẤT KINH DOANH
# =============================================================================
print("\n" + "=" * 100)
print("PHẦN III - ĐỀ XUẤT KINH DOANH (30 phút)")
print("=" * 100)

print("\n💡 CÂU 9: ĐỀ XUẤT TĂNG TỶ LỆ KÍCH HOẠT VÀ CHI TIÊU")
print("-" * 70)

# Phân tích dữ liệu thực tế để đưa ra đề xuất
activation_by_age = pd.cut(df['Age'], bins=[0, 25, 35, 45, 65], labels=['18-25', '26-35', '36-45', '46-65']).to_frame()
activation_by_age['MonthlySpending'] = df['MonthlySpending']
activation_by_age = activation_by_age.groupby('Age')['MonthlySpending'].apply(lambda x: (x > 0).sum() / len(x) * 100).round(2)

activation_by_region = df.groupby('Region')['MonthlySpending'].apply(lambda x: (x > 0).sum() / len(x) * 100).round(2)
activation_by_cardtype = df.groupby('CardType')['MonthlySpending'].apply(lambda x: (x > 0).sum() / len(x) * 100).round(2)

best_age_group = activation_by_age.idxmax()
best_age_rate = activation_by_age.max()
best_region = activation_by_region.idxmax()
best_region_rate = activation_by_region.max()
best_cardtype = activation_by_cardtype.idxmax()
best_cardtype_rate = activation_by_cardtype.max()

print("🎯 ĐỀ XUẤT TĂNG TỶ LỆ KÍCH HOẠT THẺ:")
print(f"1. Chiến dịch marketing cá nhân hóa theo nhóm tuổi {best_age_group} (tỷ lệ kích hoạt {best_age_rate:.1f}%)")
print(f"2. Ưu tiên khu vực {best_region} (tỷ lệ kích hoạt {best_region_rate:.1f}%)")
print(f"3. Tạo chương trình khuyến mãi riêng cho thẻ {best_cardtype} (tỷ lệ kích hoạt {best_cardtype_rate:.1f}%)")
print("4. Tặng điểm thưởng khi kích hoạt trong 7 ngày đầu")
print("5. Gửi SMS/Email nhắc nhở kích hoạt thẻ")

print("\n🎯 ĐỀ XUẤT TĂNG CHI TIÊU TRONG 3 THÁNG ĐẦU:")
print("1. Chương trình cashback theo giai đoạn (5% → 3% → 2%)")
print("2. Ưu đãi đặc biệt theo loại thẻ")
print("3. Chiến dịch theo khu vực địa lý")

print("\n💡 CÂU 10: ĐỀ XUẤT GIẢI PHÁP QUẢN TRỊ RỦI RO")
print("-" * 70)

# Phân tích rủi ro dựa trên dữ liệu thực tế
risk_by_cardtype = df[df['MonthlySpending'] > 0].groupby('CardType').agg({
    'DelinquencyFlag': lambda x: (x == 'Yes').sum() / len(x) * 100,
    'LatePaymentDays': 'mean',
    'CreditLimit': 'mean',
    'Income': 'mean'
}).round(2)

df['Income_Group'] = pd.cut(df['Income'], bins=3, labels=['Thấp', 'Trung bình', 'Cao'])
risk_by_income = df[df['MonthlySpending'] > 0].groupby('Income_Group').agg({
    'DelinquencyFlag': lambda x: (x == 'Yes').sum() / len(x) * 100,
    'LatePaymentDays': 'mean',
    'CreditLimit': 'mean'
}).round(2)

highest_risk_card = risk_by_cardtype.index[0]
highest_risk_rate = risk_by_cardtype.iloc[0]['DelinquencyFlag']
lowest_risk_card = risk_by_cardtype.index[-1]
lowest_risk_rate = risk_by_cardtype.iloc[-1]['DelinquencyFlag']

highest_risk_income = risk_by_income.index[0]
highest_risk_income_rate = risk_by_income.iloc[0]['DelinquencyFlag']
lowest_risk_income = risk_by_income.index[-1]
lowest_risk_income_rate = risk_by_income.iloc[-1]['DelinquencyFlag']

avg_income = df['Income'].mean()
high_income_threshold = df['Income'].quantile(0.7)
low_income_threshold = df['Income'].quantile(0.3)

print("🛡️ CHÍNH SÁCH CẤP HẠN MỨC THÔNG MINH:")
print(f"• Hạn mức tối đa = Thu nhập x 3 (dựa trên phân tích: TB thu nhập {avg_income:,.0f} VND)")
print("• Kiểm tra tỷ lệ nợ/tổng thu nhập < 40%")
print(f"• Phân loại rủi ro: {highest_risk_card} ({highest_risk_rate:.1f}% nợ xấu) vs {lowest_risk_card} ({lowest_risk_rate:.1f}% nợ xấu)")

print("\n🎯 CÁCH CHỌN NHÓM KHÁCH HÀNG MỤC TIÊU:")
print(f"• Ưu tiên: Nhóm thu nhập {lowest_risk_income} (tỷ lệ nợ xấu {lowest_risk_income_rate:.1f}%), thu nhập > {high_income_threshold:,.0f} VND/tháng")
print(f"• Hạn chế: Nhóm thu nhập {highest_risk_income} (tỷ lệ nợ xấu {highest_risk_income_rate:.1f}%), thu nhập < {low_income_threshold:,.0f} VND/tháng")

print("\n⚙️ QUY TRÌNH GIÁM SÁT RỦI RO:")
print(f"• Hệ thống cảnh báo sớm khi chi tiêu > 80% hạn mức (TB hạn mức: {df['CreditLimit'].mean():,.0f} VND)")
print("• Quy trình xử lý rủi ro theo từng giai đoạn")
print("• Chương trình hỗ trợ khách hàng gặp khó khăn")

# =============================================================================
# KẾT LUẬN VÀ KHUYẾN NGHỊ
# =============================================================================
print("\n" + "=" * 100)
print("KẾT LUẬN VÀ KHUYẾN NGHỊ CHIẾN LƯỢC")
print("=" * 100)

print("\n📈 KẾT QUẢ CHÍNH:")
print("-" * 50)
print(f"• Tỷ lệ kích hoạt thẻ hiện tại: {activation_rate:.1f}% (mục tiêu: >85%)")
print(f"• Tỷ lệ nợ xấu hiện tại: {delinquency_rate:.1f}% (mục tiêu: <15%)")
print(f"• Chi tiêu trung bình: {avg_spending:,.0f} VND (mục tiêu: tăng 20%)")

# Tính toán dữ liệu cho khuyến nghị
highest_spending_card = cardtype_spending.index[0]
highest_spending_region = region_spending.index[0]

print("\n🎯 KHUYẾN NGHỊ CHIẾN LƯỢC:")
print("-" * 50)
print(f"1. Tập trung phát triển thẻ {highest_spending_card} và {best_cardtype} (hiệu quả cao)")
print(f"2. Mở rộng thị trường tại {best_region} và {highest_spending_region}")
print("3. Cải thiện quy trình quản trị rủi ro")
print("4. Tăng cường chương trình khuyến mãi cho khách hàng mới")
print("5. Phát triển sản phẩm phù hợp với từng nhóm khách hàng")

print("\n📊 KẾT QUẢ MONG ĐỢI:")
print("-" * 50)
print(f"• Giảm tỷ lệ nợ xấu từ {delinquency_rate:.1f}% xuống còn < 15%")
print(f"• Tăng tỷ lệ kích hoạt thẻ từ {activation_rate:.1f}% lên > 85%")
print(f"• Tăng chi tiêu trung bình từ {avg_spending:,.0f} VND lên {avg_spending*1.2:,.0f} VND (+20%)")
print("• Giảm thời gian trễ thanh toán trung bình xuống < 30 ngày")

print("\n" + "=" * 100)
print("BÁO CÁO HOÀN THÀNH - CẢM ƠN!")
print("=" * 100)
