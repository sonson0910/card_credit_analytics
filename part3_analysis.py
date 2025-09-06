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

df = pd.read_csv('credit_card_data.csv')

print("=" * 80)
print("PHẦN III - ĐỀ XUẤT KINH DOANH")
print("=" * 80)

# =============================================================================
# CÂU 9: Đề xuất tăng tỷ lệ kích hoạt thẻ và tăng chi tiêu trong 3 tháng đầu
# =============================================================================
print("\nCÂU 9: ĐỀ XUẤT TĂNG TỶ LỆ KÍCH HOẠT VÀ CHI TIÊU")
print("-" * 60)

# Phân tích các yếu tố ảnh hưởng đến kích hoạt thẻ
print("A. PHÂN TÍCH CÁC YẾU TỐ ẢNH HƯỞNG ĐẾN KÍCH HOẠT THẺ:")
print("-" * 50)

# Tỷ lệ kích hoạt theo từng yếu tố
activation_by_gender = df.groupby('Gender')['MonthlySpending'].apply(lambda x: (x > 0).sum() / len(x) * 100).round(2)
activation_by_region = df.groupby('Region')['MonthlySpending'].apply(lambda x: (x > 0).sum() / len(x) * 100).round(2)
activation_by_cardtype = df.groupby('CardType')['MonthlySpending'].apply(lambda x: (x > 0).sum() / len(x) * 100).round(2)
activation_by_age_group = pd.cut(df['Age'], bins=[0, 25, 35, 45, 65], labels=['18-25', '26-35', '36-45', '46-65']).to_frame()
activation_by_age_group['MonthlySpending'] = df['MonthlySpending']
activation_by_age = activation_by_age_group.groupby('Age')['MonthlySpending'].apply(lambda x: (x > 0).sum() / len(x) * 100).round(2)

print("Tỷ lệ kích hoạt theo giới tính:")
print(activation_by_gender)
print("\nTỷ lệ kích hoạt theo khu vực:")
print(activation_by_region.sort_values(ascending=False))
print("\nTỷ lệ kích hoạt theo loại thẻ:")
print(activation_by_cardtype.sort_values(ascending=False))
print("\nTỷ lệ kích hoạt theo nhóm tuổi:")
print(activation_by_age.sort_values(ascending=False))

# Phân tích chi tiêu trong 3 tháng đầu (giả định dựa trên dữ liệu hiện tại)
print("\nB. PHÂN TÍCH CHI TIÊU TRONG 3 THÁNG ĐẦU:")
print("-" * 50)

# Chuyển đổi cột ngày tháng sang datetime
df['ActivationDate'] = pd.to_datetime(df['ActivationDate'])
df['FirstTransactionDate'] = pd.to_datetime(df['FirstTransactionDate'], errors='coerce')

# Tính toán chi tiêu trung bình theo thời gian kích hoạt
df['Days_After_Activation'] = (df['FirstTransactionDate'] - df['ActivationDate']).dt.days
early_spenders = df[(df['Days_After_Activation'] <= 30) & (df['MonthlySpending'] > 0) & (df['Days_After_Activation'].notna())]
late_spenders = df[(df['Days_After_Activation'] > 30) & (df['MonthlySpending'] > 0) & (df['Days_After_Activation'].notna())]

print(f"Số khách hàng chi tiêu trong 30 ngày đầu: {len(early_spenders)}")
print(f"Số khách hàng chi tiêu sau 30 ngày: {len(late_spenders)}")
print(f"Chi tiêu trung bình nhóm chi tiêu sớm: {early_spenders['MonthlySpending'].mean():,.0f} VND")
print(f"Chi tiêu trung bình nhóm chi tiêu muộn: {late_spenders['MonthlySpending'].mean():,.0f} VND")

print("\nC. ĐỀ XUẤT TĂNG TỶ LỆ KÍCH HOẠT THẺ:")
print("-" * 50)

# Phân tích dữ liệu thực tế để đưa ra đề xuất
best_age_group = activation_by_age.idxmax()
best_age_rate = activation_by_age.max()
best_region = activation_by_region.idxmax()
best_region_rate = activation_by_region.max()
best_cardtype = activation_by_cardtype.idxmax()
best_cardtype_rate = activation_by_cardtype.max()
best_gender = activation_by_gender.idxmax()
best_gender_rate = activation_by_gender.max()

print("1. CHIẾN DỊCH MARKETING CÁ NHÂN HÓA:")
print(f"   - Tập trung vào nhóm tuổi {best_age_group} (tỷ lệ kích hoạt {best_age_rate:.1f}%)")
print(f"   - Ưu tiên khu vực {best_region} (tỷ lệ kích hoạt {best_region_rate:.1f}%)")
print(f"   - Tạo chương trình khuyến mãi riêng cho thẻ {best_cardtype} (tỷ lệ kích hoạt {best_cardtype_rate:.1f}%)")

print("\n2. CHIẾN DỊCH KÍCH HOẠT NGAY LẬP TỨC:")
print("   - Tặng điểm thưởng khi kích hoạt trong 7 ngày đầu")
print("   - Miễn phí phí thường niên năm đầu cho khách hàng kích hoạt sớm")
print("   - Gửi SMS/Email nhắc nhở kích hoạt thẻ sau 3, 7, 14 ngày")

print("\n3. CHIẾN DỊCH THEO GIỚI TÍNH:")
if best_gender == 'Female':
    print("   - Tạo chương trình ưu đãi riêng cho nữ giới (tỷ lệ kích hoạt cao hơn)")
    print("   - Hợp tác với các thương hiệu thời trang, làm đẹp")
else:
    print("   - Tạo chương trình ưu đãi riêng cho nam giới (tỷ lệ kích hoạt cao hơn)")
    print("   - Hợp tác với các thương hiệu thể thao, công nghệ")

print("\nD. ĐỀ XUẤT TĂNG CHI TIÊU TRONG 3 THÁNG ĐẦU:")
print("-" * 50)

# Tính toán chi tiêu theo loại thẻ và khu vực
cardtype_spending = df[df['MonthlySpending'] > 0].groupby('CardType')['MonthlySpending'].agg([
    'mean', 'median', 'std', 'count'
]).round(0)
cardtype_spending.columns = ['Mean_Spending', 'Median_Spending', 'Std_Spending', 'Customer_Count']
cardtype_spending = cardtype_spending.sort_values('Mean_Spending', ascending=False)

region_spending = df[df['MonthlySpending'] > 0].groupby('Region')['MonthlySpending'].agg([
    'sum', 'mean', 'count'
]).round(0)
region_spending.columns = ['Total_Spending', 'Avg_Spending', 'Customer_Count']
region_spending = region_spending.sort_values('Total_Spending', ascending=False)

# Phân tích dữ liệu thực tế để đưa ra đề xuất
highest_spending_card = cardtype_spending.index[0]
highest_spending_amount = cardtype_spending.iloc[0]['Mean_Spending']
lowest_spending_card = cardtype_spending.index[-1]
lowest_spending_amount = cardtype_spending.iloc[-1]['Mean_Spending']

highest_spending_region = region_spending.index[0]
highest_spending_region_amount = region_spending.iloc[0]['Avg_Spending']

print("1. CHƯƠNG TRÌNH KHUYẾN MÃI THEO GIAI ĐOẠN:")
print("   - Tháng 1: Tặng 5% cashback cho tất cả giao dịch")
print("   - Tháng 2: Tặng 3% cashback + điểm thưởng gấp đôi")
print("   - Tháng 3: Tặng 2% cashback + ưu đãi đặc biệt")

print("\n2. CHIẾN DỊCH THEO LOẠI THẺ:")
print(f"   - {highest_spending_card}: Ưu đãi cao cấp (chi tiêu TB {highest_spending_amount:,.0f} VND)")
print(f"   - {lowest_spending_card}: Ưu đãi cơ bản (chi tiêu TB {lowest_spending_amount:,.0f} VND)")
print("   - Tạo chương trình khuyến mãi phù hợp với từng loại thẻ")

print("\n3. CHIẾN DỊCH THEO KHU VỰC:")
print(f"   - {highest_spending_region}: Ưu đãi shopping mall, nhà hàng cao cấp (chi tiêu TB {highest_spending_region_amount:,.0f} VND)")
print("   - Các tỉnh khác: Ưu đãi siêu thị, xăng dầu, mua sắm online")

# =============================================================================
# CÂU 10: Đề xuất giải pháp quản trị rủi ro
# =============================================================================
print("\nCÂU 10: ĐỀ XUẤT GIẢI PHÁP QUẢN TRỊ RỦI RO")
print("-" * 60)

# Phân tích rủi ro chi tiết
print("A. PHÂN TÍCH RỦI RO CHI TIẾT:")
print("-" * 50)

# Rủi ro theo loại thẻ
risk_by_cardtype = df[df['MonthlySpending'] > 0].groupby('CardType').agg({
    'DelinquencyFlag': lambda x: (x == 'Yes').sum() / len(x) * 100,
    'LatePaymentDays': 'mean',
    'CreditLimit': 'mean',
    'Income': 'mean'
}).round(2)

risk_by_cardtype.columns = ['Delinquency_Rate', 'Avg_Late_Days', 'Avg_Credit_Limit', 'Avg_Income']
print("Bảng phân tích rủi ro theo loại thẻ:")
print(risk_by_cardtype)

# Rủi ro theo nhóm thu nhập
df['Income_Group'] = pd.cut(df['Income'], bins=3, labels=['Thấp', 'Trung bình', 'Cao'])
risk_by_income = df[df['MonthlySpending'] > 0].groupby('Income_Group').agg({
    'DelinquencyFlag': lambda x: (x == 'Yes').sum() / len(x) * 100,
    'LatePaymentDays': 'mean',
    'CreditLimit': 'mean'
}).round(2)

risk_by_income.columns = ['Delinquency_Rate', 'Avg_Late_Days', 'Avg_Credit_Limit']
print("\nBảng phân tích rủi ro theo nhóm thu nhập:")
print(risk_by_income)

print("\nB. ĐỀ XUẤT 3 GIẢI PHÁP QUẢN TRỊ RỦI RO:")
print("-" * 50)

# Phân tích dữ liệu thực tế để đưa ra đề xuất
highest_risk_card = risk_by_cardtype.index[0]
highest_risk_rate = risk_by_cardtype.iloc[0]['Delinquency_Rate']
lowest_risk_card = risk_by_cardtype.index[-1]
lowest_risk_rate = risk_by_cardtype.iloc[-1]['Delinquency_Rate']

highest_risk_income = risk_by_income.index[0]
highest_risk_income_rate = risk_by_income.iloc[0]['Delinquency_Rate']
lowest_risk_income = risk_by_income.index[-1]
lowest_risk_income_rate = risk_by_income.iloc[-1]['Delinquency_Rate']

# Tính ngưỡng thu nhập dựa trên dữ liệu
avg_income = df['Income'].mean()
high_income_threshold = df['Income'].quantile(0.7)
low_income_threshold = df['Income'].quantile(0.3)

print("1. CHÍNH SÁCH CẤP HẠN MỨC THÔNG MINH:")
print("   a) Công thức tính hạn mức dựa trên thu nhập:")
print(f"      - Hạn mức tối đa = Thu nhập x 3 (dựa trên phân tích: TB thu nhập {avg_income:,.0f} VND)")
print("      - Kiểm tra tỷ lệ nợ/tổng thu nhập < 40%")
print("      - Ưu tiên khách hàng có lịch sử tín dụng tốt")
print("   b) Phân loại rủi ro theo loại thẻ:")
print(f"      - {highest_risk_card}: Rủi ro cao nhất ({highest_risk_rate:.1f}% nợ xấu) - cần kiểm soát chặt")
print(f"      - {lowest_risk_card}: Rủi ro thấp nhất ({lowest_risk_rate:.1f}% nợ xấu) - có thể mở rộng")

print("\n2. CÁCH CHỌN NHÓM KHÁCH HÀNG MỤC TIÊU:")
print("   a) Ưu tiên nhóm khách hàng ít rủi ro:")
print(f"      - Nhóm thu nhập {lowest_risk_income} (tỷ lệ nợ xấu {lowest_risk_income_rate:.1f}%)")
print(f"      - Thu nhập > {high_income_threshold:,.0f} VND/tháng")
print("      - Có lịch sử tín dụng tốt (nếu có)")
print("      - Làm việc trong ngành ổn định (công chức, giáo viên, bác sĩ)")
print("   b) Hạn chế nhóm khách hàng rủi ro cao:")
print(f"      - Nhóm thu nhập {highest_risk_income} (tỷ lệ nợ xấu {highest_risk_income_rate:.1f}%)")
print(f"      - Thu nhập < {low_income_threshold:,.0f} VND/tháng")
print("      - Làm việc trong ngành bất ổn (kinh doanh, freelancer)")

# Tính toán ngưỡng cảnh báo dựa trên dữ liệu thực tế
avg_credit_limit = df['CreditLimit'].mean()
avg_late_payment = df[df['DelinquencyFlag'] == 'Yes']['LatePaymentDays'].mean()
current_delinquency_rate = (df[df['MonthlySpending'] > 0]['DelinquencyFlag'] == 'Yes').sum() / len(df[df['MonthlySpending'] > 0]) * 100
current_activation_rate = len(df[df['MonthlySpending'] > 0]) / len(df) * 100
current_avg_spending = df[df['MonthlySpending'] > 0]['MonthlySpending'].mean()

print("\n3. QUY TRÌNH GIÁM SÁT RỦI RO:")
print("   a) Hệ thống cảnh báo sớm:")
print(f"      - Cảnh báo khi chi tiêu > 80% hạn mức (TB hạn mức: {avg_credit_limit:,.0f} VND)")
print(f"      - Cảnh báo khi trễ thanh toán > {avg_late_payment/2:.0f} ngày (TB trễ: {avg_late_payment:.0f} ngày)")
print("      - Cảnh báo khi có giao dịch bất thường")
print("   b) Quy trình xử lý rủi ro:")
print("      - Tháng 1: Gửi thông báo nhắc nhở thanh toán")
print("      - Tháng 2: Gọi điện thoại tư vấn, đề xuất kế hoạch trả nợ")
print("      - Tháng 3: Tạm khóa thẻ, yêu cầu thanh toán toàn bộ")
print("      - Tháng 4+: Chuyển sang bộ phận thu hồi nợ")
print("   c) Chương trình hỗ trợ khách hàng:")
print("      - Tái cấu trúc nợ cho khách hàng gặp khó khăn tạm thời")
print("      - Chương trình giáo dục tài chính")
print("      - Hỗ trợ tìm việc làm cho khách hàng thất nghiệp")

print("\nC. KẾT QUẢ MONG ĐỢI:")
print("-" * 50)
print(f"- Giảm tỷ lệ nợ xấu từ {current_delinquency_rate:.1f}% xuống còn < 15%")
print(f"- Tăng tỷ lệ kích hoạt thẻ từ {current_activation_rate:.1f}% lên > 85%")
print(f"- Tăng chi tiêu trung bình từ {current_avg_spending:,.0f} VND lên {current_avg_spending*1.2:,.0f} VND (+20%)")
print(f"- Giảm thời gian trễ thanh toán trung bình từ {avg_late_payment:.0f} ngày xuống < 30 ngày")

print("\n" + "=" * 80)
print("KẾT THÚC PHẦN III - ĐỀ XUẤT KINH DOANH")
print("=" * 80)

# Tạo báo cáo tổng hợp
print("\n" + "=" * 80)
print("BÁO CÁO TỔNG HỢP - VIETCAPITAL BANK CREDIT CARD ANALYSIS")
print("=" * 80)

print("\nTÓM TẮT KẾT QUẢ CHÍNH:")
print("-" * 40)
print(f"• Tổng số khách hàng: {len(df):,}")
print(f"• Tỷ lệ kích hoạt thẻ: {len(df[df['MonthlySpending'] > 0])/len(df)*100:.1f}%")
print(f"• Tỷ lệ nợ xấu: {(df[df['MonthlySpending'] > 0]['DelinquencyFlag'] == 'Yes').sum()/len(df[df['MonthlySpending'] > 0])*100:.1f}%")
print(f"• Chi tiêu trung bình: {df[df['MonthlySpending'] > 0]['MonthlySpending'].mean():,.0f} VND")
print(f"• Hạn mức tín dụng trung bình: {df['CreditLimit'].mean():,.0f} VND")

print("\nKHUYẾN NGHỊ CHIẾN LƯỢC:")
print("-" * 40)
print(f"1. Tập trung phát triển thẻ {highest_spending_card} và {best_cardtype} (hiệu quả cao)")
print(f"2. Mở rộng thị trường tại {best_region} và {highest_spending_region}")
print("3. Cải thiện quy trình quản trị rủi ro")
print("4. Tăng cường chương trình khuyến mãi cho khách hàng mới")
print("5. Phát triển sản phẩm phù hợp với từng nhóm khách hàng")
