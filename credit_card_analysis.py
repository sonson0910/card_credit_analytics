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

# Tạo dữ liệu mẫu cho VietCapital Bank Credit Card Analysis
np.random.seed(42)

# Số lượng khách hàng
n_customers = 1000

# Tạo dữ liệu
data = {
    'CustomerID': [f'VCB{str(i).zfill(6)}' for i in range(1, n_customers + 1)],
    'Age': np.random.normal(35, 10, n_customers).astype(int),
    'Gender': np.random.choice(['Male', 'Female'], n_customers, p=[0.52, 0.48]),
    'Region': np.random.choice(['HCMC', 'Hanoi', 'DaNang', 'CanTho', 'HaiPhong', 'NhaTrang'], 
                              n_customers, p=[0.35, 0.25, 0.15, 0.10, 0.10, 0.05]),
    'CardType': np.random.choice(['Platinum', 'Gold', 'Titanium', 'Classic'], 
                                n_customers, p=[0.10, 0.25, 0.30, 0.35]),
    'CreditLimit': np.random.lognormal(10, 0.5, n_customers).astype(int),
    'ActivationDate': pd.date_range('2023-01-01', '2024-01-01', periods=n_customers),
    'FirstTransactionDate': [None] * n_customers,
    'MonthlySpending': [0] * n_customers,
    'DelinquencyFlag': ['No'] * n_customers,
    'LatePaymentDays': [0] * n_customers,
    'Income': np.random.lognormal(9, 0.4, n_customers).astype(int),
    'Campaign': np.random.choice(['C1', 'C2', 'C3'], n_customers, p=[0.4, 0.35, 0.25])
}

# Tạo DataFrame
df = pd.DataFrame(data)

# Điều chỉnh Age để đảm bảo trong khoảng hợp lý
df['Age'] = np.clip(df['Age'], 18, 65)

# Điều chỉnh CreditLimit theo CardType
df.loc[df['CardType'] == 'Platinum', 'CreditLimit'] = np.random.lognormal(11.5, 0.3, 
    len(df[df['CardType'] == 'Platinum'])).astype(int)
df.loc[df['CardType'] == 'Gold', 'CreditLimit'] = np.random.lognormal(10.8, 0.4, 
    len(df[df['CardType'] == 'Gold'])).astype(int)
df.loc[df['CardType'] == 'Titanium', 'CreditLimit'] = np.random.lognormal(10.2, 0.4, 
    len(df[df['CardType'] == 'Titanium'])).astype(int)
df.loc[df['CardType'] == 'Classic', 'CreditLimit'] = np.random.lognormal(9.5, 0.5, 
    len(df[df['CardType'] == 'Classic'])).astype(int)

# Tạo FirstTransactionDate và MonthlySpending dựa trên tỷ lệ kích hoạt
activation_rate = 0.75  # 75% khách hàng kích hoạt thẻ
activated_customers = np.random.choice(n_customers, int(n_customers * activation_rate), replace=False)

for i in activated_customers:
    # Ngày giao dịch đầu tiên sau ngày kích hoạt 1-30 ngày
    days_after_activation = np.random.randint(1, 31)
    df.loc[i, 'FirstTransactionDate'] = df.loc[i, 'ActivationDate'] + timedelta(days=days_after_activation)
    
    # Chi tiêu hàng tháng dựa trên CreditLimit và Income
    base_spending = min(df.loc[i, 'CreditLimit'] * 0.3, df.loc[i, 'Income'] * 0.4)
    monthly_spending = np.random.lognormal(np.log(base_spending), 0.3)
    df.loc[i, 'MonthlySpending'] = int(monthly_spending)

# Tạo DelinquencyFlag và LatePaymentDays
for i in range(n_customers):
    if df.loc[i, 'MonthlySpending'] > 0:  # Chỉ khách hàng đã kích hoạt
        # Tỷ lệ nợ xấu dựa trên Income và CreditLimit
        risk_score = (df.loc[i, 'CreditLimit'] / df.loc[i, 'Income']) * 0.3 + \
                    (df.loc[i, 'Age'] < 25) * 0.2 + \
                    (df.loc[i, 'CardType'] == 'Classic') * 0.1
        
        if np.random.random() < risk_score:
            df.loc[i, 'DelinquencyFlag'] = 'Yes'
            df.loc[i, 'LatePaymentDays'] = np.random.randint(30, 120)

# Lưu dữ liệu
df.to_csv('credit_card_data.csv', index=False)
print("Dữ liệu đã được tạo và lưu vào credit_card_data.csv")
print(f"Tổng số khách hàng: {len(df)}")
print(f"Số khách hàng đã kích hoạt: {len(df[df['MonthlySpending'] > 0])}")
print(f"Số khách hàng chưa kích hoạt: {len(df[df['MonthlySpending'] == 0])}")
