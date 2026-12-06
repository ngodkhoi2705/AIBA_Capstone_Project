"""
ISM2411 Capstone - Arena Ticket Sales Analysis
Author: Dang Khoi Ngo
Date:   [Submission Date]

Business Questions:
  1. Which event types bring in the most revenue, and in which months?
  2. Do last-minute buyers pay more, and how do they buy?
  3. Which event types have the highest share of refunded orders?
  4. Which fan types drive the most revenue, and how do their average orders compare?

AI Disclosure: I use it to check the code errors and explain some code terms that I don't understand. I also use it to help me write the report.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs('charts', exist_ok=True)

print('--- 1. Load ---')
df = pd.read_csv('data/capstone_ticket_sales.csv')
print(f'Raw shape: {df.shape}')
print(df.head())
df.info()
print(df.isnull().sum())
# Issues: spaces/capitals in column names, blank dates (36), blank channels (103), blank days_before_event (110), prices stored as text with "$", negative prices (refunds), event_type typos, duplicates, 9999 tickets

print('--- 2. Clean ---')
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Dates are typed several ways (2025-03-14, 03/14/2025, March 14 2025), format='mixed' reads each one on its own so real dates are kept; blanks and junk like TBD, unknown and 2025-02-30 become NaT. 
# Rows with no usable date are dropped: cannot place an order in a month
df['purchase_date'] = pd.to_datetime(df['purchase_date'], errors='coerce', format='mixed')
print(f'Dates that could not be read: {df["purchase_date"].isna().sum()}')
df = df.dropna(subset=['purchase_date'])

# Price is text like "$60.83"; strip the "$" so it can be a float
df['ticket_price'] = df['ticket_price'].str.replace('$', '', regex=False)
df['ticket_price'] = df['ticket_price'].str.replace(',', '', regex=False).astype(float)

# Same event typed different ways (concert, CONCERT, Concrt): make it one
for col in ['event_type', 'seat_section', 'sales_channel', 'fan_type']:
    df[col] = df[col].str.replace(r'\s+', ' ', regex=True).str.strip().str.title()
df['event_type'] = df['event_type'].replace({'Concrt': 'Concert'})

# Blank channel: keep the order (revenue is real) and label it Unknown
df['sales_channel'] = df['sales_channel'].fillna('Unknown')

# Blank days_before_event (110 rows) is left blank on purpose: only Q2 uses it, and filling with the median (9 days) would wrongly count those orders as "earlier" orders. They stay in the data for Q1, Q3 and Q4.

# 9999 tickets is a typed placeholder and 0 tickets is not a real order
df = df[(df['tickets'] > 0) & (df['tickets'] != 9999)]

# Exact duplicates would count the same order twice
df = df.drop_duplicates()
print(f'Clean shape: {df.shape}')

print('--- 3. Derived columns ---')
df['revenue'] = (df['ticket_price'] * df['tickets']).round(2)
df['month'] = df['purchase_date'].dt.month

# Negative price = refund (real money back). Keep refunds separate: Q1, Q2 and Q4 are about sales, Q3 is about refunds
refunds = df[df['ticket_price'] < 0]
sales = df[df['ticket_price'] >= 0].copy()
print(f'Sales orders: {len(sales)}')
print(f'Refunded orders: {len(refunds)}')

print('--- 4. Descriptive summary ---')
print(df.describe())

print('--- 5. Q1: Revenue by event type and month ---')
by_event = sales.groupby('event_type')['revenue'].sum().reset_index()
by_event = by_event.sort_values('revenue', ascending=False)
print(by_event)

plt.figure(figsize=(10, 5))
plt.bar(by_event['event_type'], by_event['revenue'], color='steelblue')
plt.title('Total Revenue by Event Type')
plt.xlabel('Event Type')
plt.ylabel('Revenue ($)')
plt.savefig('charts/q1_revenue_by_event.png')
plt.close()

by_month = sales.groupby(['month', 'event_type'])['revenue'].sum().reset_index()
plt.figure(figsize=(10, 5))
sns.lineplot(data=by_month, x='month', y='revenue', hue='event_type', marker='o')
plt.xticks(range(1, 13))
plt.title('Monthly Revenue by Event Type')
plt.xlabel('Month')
plt.ylabel('Revenue ($)')
plt.savefig('charts/q1_monthly_by_event.png')
plt.close()

top_event = by_event.iloc[0]
top_share = top_event['revenue'] / sales['revenue'].sum() * 100
peak = by_month[by_month['event_type'] == top_event['event_type']]
peak_month = peak.loc[peak['revenue'].idxmax(), 'month']
print(f'Q1: {top_event["event_type"]} drove ${top_event["revenue"]:,.2f}, '
      f'{top_share:.1f}% of total revenue, peaking in month {peak_month}.')

print('--- 6. Q2: Last-minute buyers ---')
# Q2 needs days_before_event, so skip orders where it is blank
q2 = sales.dropna(subset=['days_before_event']).copy()
# Last-minute = ordered 7 or fewer days before the event
q2['last_minute'] = q2['days_before_event'] <= 7
avg_price = q2.groupby('last_minute')['ticket_price'].mean()
lm_price = avg_price[True]
other_price = avg_price[False]
diff_pct = (lm_price / other_price - 1) * 100

plt.figure(figsize=(8, 5))
plt.bar(['Earlier orders', 'Last-minute orders'], [other_price, lm_price],
        color=['gray', 'darkorange'])
plt.title('Average Ticket Price: Last-Minute vs Earlier Orders')
plt.xlabel('Order Timing')
plt.ylabel('Average Ticket Price ($)')
plt.savefig('charts/q2_price_by_timing.png')
plt.close()

channels = q2[q2['last_minute']]['sales_channel'].value_counts(normalize=True) * 100
plt.figure(figsize=(10, 5))
plt.bar(channels.index, channels.values, color='seagreen')
plt.title('Sales Channel Share of Last-Minute Orders')
plt.xlabel('Sales Channel')
plt.ylabel('Share of Last-Minute Orders (%)')
plt.savefig('charts/q2_last_minute_channels.png')
plt.close()

print(f'Q2: Last-minute buyers paid ${lm_price:,.2f} per ticket vs '
      f'${other_price:,.2f} for earlier buyers ({diff_pct:+.1f}%). '
      f'{channels.index[0]} was the top channel at {channels.iloc[0]:.1f}%.')

print('--- 7. Q3: Refund rate by event type ---')
orders = df.groupby('event_type').size()
refund_counts = refunds.groupby('event_type').size().reindex(orders.index, fill_value=0)
refund_rate = (refund_counts / orders * 100).sort_values(ascending=False)
print(refund_rate.round(1))

plt.figure(figsize=(10, 5))
plt.bar(refund_rate.index, refund_rate.values, color='crimson')
plt.title('Refund Rate by Event Type')
plt.xlabel('Event Type')
plt.ylabel('Refunded Orders (% of Orders)')
plt.savefig('charts/q3_refund_rate.png')
plt.close()

overall_rate = len(refunds) / len(df) * 100
print(f'Q3: {refund_rate.index[0]} had the highest refund rate at '
      f'{refund_rate.iloc[0]:.1f}% of its orders, vs {overall_rate:.1f}% overall.')

print('--- 8. Q4: Revenue by fan type ---')
# Two bar charts side by side: total revenue and average order tell different stories (many small orders vs few big ones)
fan = sales.groupby('fan_type').agg(orders=('revenue', 'size'),
                                    total=('revenue', 'sum'),
                                    avg_order=('revenue', 'mean')).reset_index()
fan = fan.sort_values('total', ascending=False)
print(fan)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(fan['fan_type'], fan['total'], color='slateblue')
axes[0].set_title('Total Revenue by Fan Type')
axes[0].set_xlabel('Fan Type')
axes[0].set_ylabel('Revenue ($)')
axes[1].bar(fan['fan_type'], fan['avg_order'], color='goldenrod')
axes[1].set_title('Average Order Value by Fan Type')
axes[1].set_xlabel('Fan Type')
axes[1].set_ylabel('Average Order ($)')
plt.tight_layout()
plt.savefig('charts/q4_revenue_by_fan_type.png')
plt.close()

top_fan = fan.iloc[0]
rev_share = top_fan['total'] / fan['total'].sum() * 100
order_share = top_fan['orders'] / fan['orders'].sum() * 100
print(f'Q4: {top_fan["fan_type"]} orders were {order_share:.1f}% of orders '
      f'but {rev_share:.1f}% of revenue, averaging ${top_fan["avg_order"]:,.2f} per order.')

print('--- 9. Save clean data ---')
df.to_csv('data/clean_data.csv', index=False)
print('Capstone complete. Clean data saved to data/clean_data.csv')