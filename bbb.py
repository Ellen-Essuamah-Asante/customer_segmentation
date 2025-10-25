import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# Set page config
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

# Function to load data
if page == "Customer Lookup":
    st.header("Customer Lookup")
    customer_ids = base_df["Customer_ID"].unique()
    selected_customer = st.selectbox("Select Customer ID", customer_ids)
    customer_info = base_df[base_df["Customer_ID"] == selected_customer]
    st.write("Customer Details:")
    st.dataframe(customer_info)


@st.cache_data
def load_data():
    try:
        rfm = pd.read_excel("RFM_Data.xlsx")
        trans = pd.read_excel("Transaction_Data.xlsx")
        return rfm, trans
    except FileNotFoundError:
        st.error(
            "Data files not found. Please ensure RFM_Data.xlsx and Transaction_Data.xlsx are in the correct location.")
        return None, None

# Function to process data (similar to notebook)


def process_data(rfm, trans):
    # Clean column names
    rfm.columns = rfm.columns.str.strip()
    trans.columns = trans.columns.str.strip()

    # Process transactions
    trans['Date'] = pd.to_datetime(trans['Date'], errors='coerce')
    trans['Product(s)'] = trans['Product(s)'].fillna('Unknown Product')

    # Calculate transaction summaries
    order_count = trans.groupby("Customer_ID")[
        "Order #"].nunique().reset_index(name="Num_Orders")
    items_sold = trans.groupby("Customer_ID")["Items sold"].sum(
    ).reset_index(name="Total_Items_Trans")
    net_sales = trans.groupby("Customer_ID")["Net_Sales"].sum(
    ).reset_index(name="Total_Net_Sales_Trans")
    recency = trans.groupby("Customer_ID")["Date"].max(
    ).reset_index(name="Last_Purchase_Date")

    # Merge summaries
    trans_summary = (order_count
                     .merge(items_sold, on="Customer_ID", how="outer")
                     .merge(net_sales, on="Customer_ID", how="outer")
                     .merge(recency, on="Customer_ID", how="outer"))

    # Calculate recency days
    latest_date = trans["Date"].max()
    trans_summary["Recency_Days"] = (
        latest_date - trans_summary["Last_Purchase_Date"]).dt.days

    return trans_summary


def segment_customer(score):
    if score >= 13:  # Top 20% (13-15 points)
        return "Champions"
    elif score >= 11:  # Next 20% (11-12 points)
        return "Loyal Customers"
    elif score >= 9:  # Middle 20% (9-10 points)
        return "Potential Loyalists"
    elif score >= 7:  # Next 20% (7-8 points)
        return "At Risk"
    else:  # Bottom 20% (3-6 points)
        return "Lost Customers"


# Main app
st.title("Customer Segmentation Dashboard")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Visualizations", "Customer Segments", "Customer Lookup",
                        "Retention Matrix", "Predictions", "Churn Prediction", "Recommendations"])

# Load data
rfm, trans = load_data()

if rfm is not None and trans is not None:
    # Process data
    trans_summary = process_data(rfm, trans)

    # Merge RFM with transaction summary
    merged_df = pd.merge(rfm, trans_summary, on="Customer_ID", how="left")

    # Create base dataframe for analysis
    base_df = merged_df[[
        "Customer_ID", "Frequency", "Monetary", "Avg_Order_Value",
        "Customer_Lifetime_Days", "Purchase_Rate", "Customer_Type",
        "Attribution", "Total_Items_Sold", "Num_Orders", "Total_Items_Trans",
        "Total_Net_Sales_Trans", "Recency_Days"
    ]].copy()

    # Calculate RFM scores with 5 ranges
    rfm_seg = base_df.copy()
    rfm_seg["R_Score"] = pd.qcut(rfm_seg["Recency_Days"], 5, labels=[
                                 # Higher score for lower recency
                                 5, 4, 3, 2, 1]).astype(int)
    rfm_seg["F_Score"] = pd.qcut(rfm_seg["Frequency"].rank(method="first"), 5, labels=[
                                 # Higher score for higher frequency
                                 1, 2, 3, 4, 5]).astype(int)
    rfm_seg["M_Score"] = pd.qcut(rfm_seg["Monetary"].rank(method="first"), 5, labels=[
                                 # Higher score for higher monetary
                                 1, 2, 3, 4, 5]).astype(int)
    rfm_seg["RFM_Score"] = rfm_seg["R_Score"] + \
        rfm_seg["F_Score"] + rfm_seg["M_Score"]  # Range will be 3-15
    rfm_seg["Segment"] = rfm_seg["RFM_Score"].apply(segment_customer)

    # Page content
    # Helper function to format large numbers

    def format_large_number(num):
        if num >= 1e9:  # Billions
            return f"{num/1e9:.1f}B"
        elif num >= 1e6:  # Millions
            return f"{num/1e6:.1f}M"
        elif num >= 1e3:  # Thousands
            return f"{num/1e3:.1f}K"
        else:
            return f"{num:.0f}"

    def format_currency(num):
        if num >= 1e9:  # Billions
            return f"₦{num/1e9:.1f}B"
        elif num >= 1e6:  # Millions
            return f"₦{num/1e6:.1f}M"
        elif num >= 1e3:  # Thousands
            return f"₦{num/1e3:.1f}K"
        else:
            return f"₦{num:.0f}"

    if page == "Overview":
        st.header("Data Overview")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Dataset Information")
            st.write(f"Total Customers: {format_large_number(len(rfm))}")
            st.write(f"Total Transactions: {format_large_number(len(trans))}")
            st.write(
                f"Date Range: {trans['Date'].min().date()} to {trans['Date'].max().date()}")

        with col2:
            st.subheader("Key Performance Indicators (KPIs)")

            # Calculate KPIs
            total_revenue = base_df['Monetary'].sum()
            total_net_sales = base_df['Total_Net_Sales_Trans'].sum()
            total_orders = base_df['Num_Orders'].sum()
            total_items = base_df['Total_Items_Trans'].sum()
            avg_order_value = total_net_sales / total_orders if total_orders > 0 else 0

            # Display metrics in a more visual way using st.metric
            metrics_col1, metrics_col2 = st.columns(2)

            with metrics_col1:
                st.metric("Total Revenue", format_currency(total_revenue))
                st.metric("Total Net Sales", format_currency(total_net_sales))
                st.metric("Total Orders", format_large_number(total_orders))

            with metrics_col2:
                st.metric("Total Items Sold", format_large_number(total_items))
                st.metric("Average Order Value",
                          format_currency(avg_order_value))
                st.metric("Average Customer Lifetime",
                          f"{base_df['Customer_Lifetime_Days'].mean():.0f} days")

    elif page == "Customer Segments":
        st.header("Customer Segments Analysis")

        # Segment distribution
        segment_counts = rfm_seg["Segment"].value_counts()
        segment_revenue = rfm_seg.groupby("Segment")["Monetary"].sum()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Segment Distribution")
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(range(len(segment_counts)), segment_counts.values)
            plt.title("Customer Distribution by Segment")
            plt.xlabel("Segment")
            plt.ylabel("Number of Customers")

            # Add data labels and remove ticks
            ax.set_xticks(range(len(segment_counts)))
            ax.set_xticklabels(segment_counts.index, rotation=45)
            ax.yaxis.set_ticks([])  # Remove y-axis ticks

            # Add value labels on the bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height):,}',
                        ha='center', va='bottom')

            st.pyplot(fig)

        with col2:
            st.subheader("Revenue by Segment")
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(range(len(segment_revenue)), segment_revenue.values)
            plt.title("Revenue Distribution by Segment")
            plt.xlabel("Segment")
            plt.ylabel("Total Revenue")

            # Add data labels and remove ticks
            ax.set_xticks(range(len(segment_revenue)))
            ax.set_xticklabels(segment_revenue.index, rotation=45)
            ax.yaxis.set_ticks([])  # Remove y-axis ticks

            # Add value labels on the bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'₦{height/1e6:.1f}M',
                        ha='center', va='bottom')

            st.pyplot(fig)

        # Segment details
        st.subheader("Segment Details")
        segment_metrics = rfm_seg.groupby("Segment").agg({
            "Recency_Days": "mean",
            "Frequency": "mean",
            "Monetary": "mean",
            "Customer_ID": "count"
        }).round(2)
        segment_metrics.columns = [
            "Avg Recency (days)", "Avg Frequency", "Avg Monetary Value", "Customer Count"]
        st.dataframe(segment_metrics)

    elif page == "Visualizations":
        st.header("Business Performance & Customer Segmentation")

        # Create tabs for different visualization categories
        tab1, tab2 = st.tabs(["Business Metrics", "Segmentation Analysis"])

        with tab1:
            st.subheader("Revenue and Sales Trends")

            # Date range selector
            min_date = trans['Date'].min().date()
            max_date = trans['Date'].max().date()

            col1, col2 = st.columns(2)
            with col1:
                start_date = st.date_input(
                    "Start Date", min_date, min_value=min_date, max_value=max_date)
            with col2:
                end_date = st.date_input(
                    "End Date", max_date, min_value=min_date, max_value=max_date)

            # Filter data based on date range
            mask = (trans['Date'].dt.date >= start_date) & (
                trans['Date'].dt.date <= end_date)
            filtered_trans = trans[mask]

            # Prepare yearly data
            filtered_trans['Year'] = filtered_trans['Date'].dt.year
            yearly_metrics = filtered_trans.groupby('Year').agg({
                'Net_Sales': 'sum',
                'Items sold': 'sum'
            }).reset_index()

            # Moving average window selector (years)
            ma_window = st.slider('Moving Average Window (years)', 1, min(
                5, max(1, len(yearly_metrics))), value=1)

            # Revenue and Net Sales Trend
            fig, ax = plt.subplots(figsize=(12, 6))

            # Original data
            line = ax.plot(yearly_metrics['Year'], yearly_metrics['Net_Sales'] / 1e6,
                           marker='o', label='Net Sales', linewidth=2, color='#6A994E')[0]

            # Add data labels for original data
            for x, y in zip(yearly_metrics['Year'], yearly_metrics['Net_Sales'] / 1e6):
                ax.annotate(f'₦{y:.1f}M',
                            (x, y),
                            textcoords="offset points",
                            xytext=(0, 10),
                            ha='center')

            # Moving average if we have enough data points
            if len(yearly_metrics) > ma_window:
                rolling_mean = yearly_metrics['Net_Sales'].rolling(
                    window=ma_window).mean()
                ma_line = ax.plot(yearly_metrics['Year'], rolling_mean / 1e6,
                                  '--', label=f'{ma_window}-Year Moving Average',
                                  color='red', linewidth=2)[0]

                # Add data labels for moving average
                for x, y in zip(yearly_metrics['Year'], rolling_mean / 1e6):
                    if not np.isnan(y):  # Skip NaN values from rolling mean
                        ax.annotate(f'₦{y:.1f}M',
                                    (x, y),
                                    textcoords="offset points",
                                    xytext=(0, -15),
                                    ha='center',
                                    color='red')

            plt.title('Yearly Net Sales Trend')
            plt.xlabel('Year')
            plt.ylabel("Net Sales (Millions ₦)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            # Remove y-axis ticks since we have data labels
            ax.yaxis.set_ticks([])
            st.pyplot(fig)

            # Show summary metrics for selected period
            st.subheader("Selected Period Summary")
            period_metrics = {
                "Total Net Sales": filtered_trans['Net_Sales'].sum(),
                "Total Items Sold": filtered_trans['Items sold'].sum(),
                "Number of Transactions": len(filtered_trans),
                "Average Transaction Value": filtered_trans['Net_Sales'].mean()
            }

            # Display metrics in columns
            cols = st.columns(4)
            for col, (metric, value) in zip(cols, period_metrics.items()):
                with col:
                    if 'Sales' in metric or 'Value' in metric:
                        st.metric(metric, f"₦{value/1e6:.1f}M")
                    else:
                        st.metric(metric, f"{value:,.0f}")

            # Attribution by Revenue
            st.subheader("Top 5 Attribution Sources by Revenue")
            attribution_revenue = rfm_seg.groupby(
                'Attribution')['Monetary'].sum().sort_values(ascending=True)
            top_5_attribution = attribution_revenue.tail(5)

            fig, ax = plt.subplots(figsize=(12, 6))
            bars = ax.barh(top_5_attribution.index,
                           top_5_attribution.values / 1e6,
                           color=['#386641', '#6A994E', '#A7C957', '#4F772D', '#84A98C'])
            plt.title('Top 5 Attribution Sources by Revenue')
            plt.xlabel('Revenue (Millions ₦)')

            # Add value labels on the bars
            for bar in bars:
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2,
                        f'₦{width:.1f}M',
                        ha='left', va='center', fontweight='bold')
            st.pyplot(fig)

            # Customer Type Ratio
            st.subheader("Customer Type Distribution")
            customer_type_counts = rfm_seg['Customer_Type'].value_counts()

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

            # Pie chart
            ax1.pie(customer_type_counts.values, labels=customer_type_counts.index,
                    autopct='%1.1f%%', startangle=90,
                    colors=['#386641', '#6A994E', '#A7C957', '#4F772D', '#84A98C'])
            ax1.set_title('Customer Type Distribution (Pie)')

            # Bar chart
            bars = ax2.bar(customer_type_counts.index,
                           customer_type_counts.values,
                           color=['#386641', '#6A994E', '#A7C957'])
            ax2.set_title('Customer Type Distribution (Bar)')
            ax2.set_ylabel('Number of Customers')

            # Add value labels on the bars
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                         f'{int(height):,}',
                         ha='center', va='bottom')

            plt.tight_layout()
            st.pyplot(fig)

            # Yearly Net Sales Analysis (yearly interval only)
            st.subheader("Net Sales Trend (Yearly)")

            # Chart type selector for yearly view
            chart_type = st.radio(
                "Chart Type", ["Line", "Bar", "Area"], horizontal=True)

            fig, ax = plt.subplots(figsize=(12, 6))

            years = yearly_metrics['Year']
            sales_m = yearly_metrics['Net_Sales'] / 1e6

            if chart_type == "Line":
                ax.plot(years, sales_m, marker='o',
                        linewidth=2, label='Annual Net Sales')
                # Add linear trend line
                if len(years) >= 2:
                    z = np.polyfit(range(len(years)), sales_m, 1)
                    p = np.poly1d(z)
                    ax.plot(years, p(range(len(years))), '--',
                            color='red', label='Trend Line')
            if chart_type == "Bar":
                bars = ax.bar(years.astype(str), sales_m,
                              alpha=0.8, color='#4F772D')
                # Add data labels
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                            f'₦{height:.1f}M',
                            ha='center', va='bottom')
            else:
                ax.fill_between(years.astype(str), sales_m,
                                alpha=0.3, color='#A7C957')
                line = ax.plot(years.astype(str), sales_m,
                               linewidth=2, color='#6A994E')[0]
                # Add data labels for the line
                for x, y in zip(years.astype(str), sales_m):
                    ax.annotate(f'₦{y:.1f}M',
                                (x, y),
                                textcoords="offset points",
                                xytext=(0, 10),
                                ha='center')

            plt.title('Yearly Net Sales Trend')
            plt.xlabel('Year')
            plt.ylabel('Net Sales (Millions $)')
            plt.grid(True, alpha=0.3)
            if chart_type == "Line":
                plt.legend()
            # Remove y-axis ticks since we have data labels
            ax.yaxis.set_ticks([])
            plt.tight_layout()
            st.pyplot(fig)

            # Show growth metrics for the selected yearly period
            if len(yearly_metrics) > 1:
                first_year_sales = yearly_metrics['Net_Sales'].iloc[0]
                last_year_sales = yearly_metrics['Net_Sales'].iloc[-1]
                growth = ((last_year_sales - first_year_sales) /
                          first_year_sales) * 100 if first_year_sales != 0 else np.nan

                growth_col1, growth_col2 = st.columns(2)
                with growth_col1:
                    st.metric("Period Growth", f"{growth:.1f}%",
                              delta=f"₦{(last_year_sales - first_year_sales)/1e6:.1f}M")
                with growth_col2:
                    st.metric("Annual Average",
                              f"₦{yearly_metrics['Net_Sales'].mean()/1e6:.1f}M")

        with tab2:
            st.subheader("Customer Segmentation Analysis")

            # Scatter plot of Recency vs Monetary value colored by segment
            fig, ax = plt.subplots(figsize=(12, 8))
            for segment in rfm_seg["Segment"].unique():
                mask = rfm_seg["Segment"] == segment
                plt.scatter(rfm_seg[mask]["Recency_Days"],
                            rfm_seg[mask]["Monetary"],
                            label=segment,
                            alpha=0.6)
            plt.xlabel("Recency (days)")
            plt.ylabel("Monetary Value")
            plt.legend()
            plt.title("Customer Distribution by Recency and Monetary Value")
            st.pyplot(fig)

            # Distribution plots
            st.subheader("Feature Distributions by Segment")
            feature = st.selectbox("Select Feature",
                                   ["Recency_Days", "Frequency", "Monetary", "Avg_Order_Value"])

            fig, ax = plt.subplots(figsize=(12, 6))
            sns.boxplot(data=rfm_seg, x="Segment", y=feature)
            plt.title(f"{feature} Distribution by Segment")
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)

    elif page == "Retention Matrix":
        st.header("Year-on-Year Retention Matrix")

        # Prepare transaction years
        trans['Year'] = trans['Date'].dt.year

        # Unique customer-year pairs (customer active in that year)
        cust_year = trans[['Customer_ID', 'Year']].drop_duplicates()

        # Cohort year = customer's first purchase year
        cohort_year = cust_year.groupby('Customer_ID')[
            'Year'].min().reset_index()
        cohort_year.columns = ['Customer_ID', 'CohortYear']

        # Merge to get cohort info for each customer-year
        cust_year = cust_year.merge(cohort_year, on='Customer_ID')

        # Count active customers per cohort year by calendar year
        cohort_pivot = (
            cust_year.groupby(['CohortYear', 'Year'])['Customer_ID']
            .nunique()
            .reset_index(name='ActiveCustomers')
            .pivot(index='CohortYear', columns='Year', values='ActiveCustomers')
            .fillna(0)
        )

        # Cohort sizes (number of customers in each cohort year)
        cohort_sizes = cohort_year.groupby(
            'CohortYear')['Customer_ID'].nunique().sort_index()

        # Compute retention matrix (proportion of cohort active in each year)
        retention = cohort_pivot.div(cohort_sizes, axis=0)

        st.write("Cohort sizes:")
        st.dataframe(cohort_sizes.rename('CohortSize'))

        show_percent = st.checkbox('Show as percent', value=True)

        st.subheader('Retention Matrix')
        if retention.empty:
            st.info('Not enough data to compute retention matrix.')
        else:
            # Display retention heatmap
            fig, ax = plt.subplots(
                figsize=(12, max(4, 0.5 * len(retention.index))))
            if show_percent:
                sns.heatmap(retention, annot=True,
                            fmt='.1%', cmap='YlGnBu', ax=ax)
            else:
                sns.heatmap(cohort_pivot, annot=True,
                            fmt='.0f', cmap='YlGnBu', ax=ax)
            plt.title('Year-on-Year Retention by Cohort Year')
            plt.ylabel('Cohort Year (First Purchase)')
            plt.xlabel('Calendar Year')
            st.pyplot(fig)

            st.subheader('Retention Table')
            if show_percent:
                display_df = retention.round(3)
            else:
                display_df = cohort_pivot
            st.dataframe(display_df)

            # Offer CSV download
            csv = display_df.reset_index().to_csv(index=False)
            st.download_button('Download retention CSV', data=csv,
                               file_name='retention_matrix.csv', mime='text/csv')

    elif page == "Predictions":
        st.header("Customer Segment Prediction")

        # UI controls
        tau = st.slider('Recency decay (days, larger = longer memory)',
                        min_value=30, max_value=2000, value=365, step=30)
        n_neighbors = st.number_input(
            'Number of similar customers to consider', min_value=1, max_value=50, value=5)
        n_recs = st.number_input(
            'Number of product recommendations', min_value=1, max_value=20, value=5)

        @st.cache_data
        def build_recommender(trans_df, tau_days=365):
            df = trans_df.copy()
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            latest = df['Date'].max()
            df['days_diff'] = (latest - df['Date']).dt.days
            df['recency_weight'] = np.exp(-df['days_diff'] / float(tau_days))

            # Weighted items sold by recency
            # Ensure Items sold is numeric
            df['Items sold'] = pd.to_numeric(
                df['Items sold'], errors='coerce').fillna(0)
            df['weighted_items'] = df['Items sold'] * df['recency_weight']

            # Aggregate to customer x product weighted counts
            cust_prod = df.groupby(['Customer_ID', 'Product(s)'])[
                'weighted_items'].sum().unstack(fill_value=0)

            # Build sparse matrix
            mat = csr_matrix(cust_prod.values)

            # Fit NearestNeighbors
            nn = NearestNeighbors(metric='cosine', algorithm='brute')
            nn.fit(mat)

            customers = cust_prod.index.tolist()
            products = cust_prod.columns.tolist()
            return nn, mat, customers, products, cust_prod

        # Require at least some rows
        if trans.shape[0] == 0:
            st.info('Transaction dataset is empty — cannot build recommendations.')
        else:
            nn_model, nn_mat, cust_list, prod_list, cust_prod_df = build_recommender(
                trans, tau)

            # Select customer
            sel_customer = st.selectbox(
                'Pick a customer to recommend for', options=cust_list)

            if st.button('Generate Recommendations'):
                if sel_customer not in cust_list:
                    st.warning(
                        'Selected customer not in transactions — showing top popular products instead.')
                    top_products = (trans.groupby('Product(s)')[
                                    'Items sold'].sum().sort_values(ascending=False).head(n_recs))
                    st.table(top_products.reset_index().rename(
                        columns={'Items sold': 'TotalItemsSold'}))
                else:
                    idx = cust_list.index(sel_customer)
                    # kneighbors returns distances and neighbor indices
                    distances, indices = nn_model.kneighbors(
                        nn_mat[idx], n_neighbors=n_neighbors+1)
                    # distances shape (1, k+1)
                    distances = distances.flatten()
                    indices = indices.flatten()

                    # remove self if present (distance zero)
                    mask = indices != idx
                    neigh_idx = indices[mask]
                    neigh_dist = distances[mask]

                    if neigh_idx.size == 0:
                        st.info(
                            'No similar customers found — showing popular products instead.')
                        top_products = (trans.groupby('Product(s)')[
                                        'Items sold'].sum().sort_values(ascending=False).head(n_recs))
                        st.table(top_products.reset_index().rename(
                            columns={'Items sold': 'TotalItemsSold'}))
                    else:
                        # similarity = 1 - distance
                        sim = 1 - neigh_dist

                        # Aggregate neighbor product vectors weighted by similarity
                        neighbor_matrix = nn_mat[neigh_idx].toarray()
                        weights = sim.reshape(-1, 1)
                        scored = (neighbor_matrix * weights).sum(axis=0)

                        # Build product score dataframe
                        prod_scores = pd.DataFrame(
                            {'Product': prod_list, 'Score': scored})

                        # Diagnostics: if all scores are zero, show debug info
                        if np.allclose(scored, 0):
                            st.warning(
                                'All product scores are zero — running diagnostics')
                            # Show selected customer's purchase vector summary
                            try:
                                cust_row = cust_prod_df.loc[sel_customer]
                                st.write('Selected customer weighted purchase sum:', float(
                                    cust_row.sum()))
                            except Exception:
                                st.write(
                                    'Could not locate selected customer in customer-product matrix')

                            # Show neighbor raw sums and similarities
                            try:
                                neigh_sums = neighbor_matrix.sum(axis=1)
                                st.write(
                                    'Neighbor weighted purchase sums:', neigh_sums.tolist())
                                st.write('Neighbor similarities:',
                                         sim.tolist())
                            except Exception:
                                st.write(
                                    'Could not compute neighbor diagnostics')

                            # Show top products by raw score
                            st.write('Top products by raw score (sample):')
                            st.dataframe(prod_scores.sort_values(
                                'Score', ascending=False).head(20))

                            # Show a snippet of customer-product matrix for neighbors
                            try:
                                st.write(
                                    'Customer-product rows for selected neighbors:')
                                st.dataframe(
                                    cust_prod_df.iloc[neigh_idx].head())
                            except Exception:
                                pass

                        # Exclude products the customer already has
                        cust_row = cust_prod_df.loc[sel_customer]
                        purchased_mask = cust_row > 0
                        recommendations = prod_scores.loc[~prod_scores['Product'].isin(
                            cust_row[purchased_mask].index)]

                        recommendations = recommendations.sort_values(
                            'Score', ascending=False).head(n_recs)

                        st.subheader('Recommended Products')
                        if recommendations.empty:
                            st.info(
                                'No new product recommendations available for this customer.')
                        else:
                            st.table(recommendations.reset_index(drop=True))
                            # Download option
                            csv = recommendations.to_csv(index=False)
                            st.download_button('Download recommendations CSV', data=csv,
                                               file_name=f'recommendations_{sel_customer}.csv', mime='text/csv')

    elif page == "Predictions":
        st.header("Customer Segment Prediction")

        # Model Training Section
        st.subheader("Model Training")

        # Prepare features for modeling
        X = rfm_seg[["Recency_Days", "Frequency", "Monetary"]]
        y = rfm_seg["Segment"]

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Model performance
        train_accuracy = accuracy_score(y_train, model.predict(X_train))
        test_accuracy = accuracy_score(y_test, model.predict(X_test))

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Training Accuracy", f"{train_accuracy:.2%}")
        with col2:
            st.metric("Testing Accuracy", f"{test_accuracy:.2%}")

        # Save model
        try:
            with open('rfm_segment_model.pkl', 'wb') as file:
                pickle.dump(model, file)
            st.success("Model trained and saved successfully!")
        except Exception as e:
            st.error(f"Error saving model: {str(e)}")
            st.stop()

        # Create prediction interface
        st.subheader("Predict Customer Segment")
        st.write("Enter customer behavior metrics to predict their segment:")

        col1, col2, col3 = st.columns(3)

        with col1:
            recency = st.number_input("Days Since Last Purchase",
                                      min_value=0,
                                      max_value=2000,
                                      value=100)

        with col2:
            frequency = st.number_input("Number of Purchases",
                                        min_value=0,
                                        max_value=1000,
                                        value=5)

        with col3:
            monetary = st.number_input("Total Spend Amount",
                                       min_value=0,
                                       max_value=10000000,
                                       value=1000)

        if st.button("Predict Segment"):
            # Prepare and scale input data
            input_data = np.array([[recency, frequency, monetary]])
            input_scaled = scaler.transform(input_data)

            # Make prediction
            try:
                prediction = model.predict(input_scaled)
                probabilities = model.predict_proba(input_scaled)
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.stop()

            # Display results
            st.subheader("Prediction Results")
            st.write(f"Predicted Segment: **{prediction[0]}**")

            st.write("Probability Distribution:")
            prob_df = pd.DataFrame({
                'Segment': model.classes_,
                'Probability': probabilities[0]
            })
            prob_df = prob_df.sort_values('Probability', ascending=False)

            # Create bar chart of probabilities
            fig, ax = plt.subplots(figsize=(10, 4))
            plt.bar(prob_df['Segment'], prob_df['Probability'])
            plt.title('Segment Prediction Probabilities')
            plt.ylabel('Probability')
            plt.xticks(rotation=45)
            st.pyplot(fig)

            # Display feature importance
            st.subheader("Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': ["Recency", "Frequency", "Monetary"],
                'Importance': model.feature_importances_
            })
            importance_df = importance_df.sort_values(
                'Importance', ascending=False)

            fig, ax = plt.subplots(figsize=(10, 4))
            plt.bar(importance_df['Feature'], importance_df['Importance'])
            plt.title('Feature Importance for Segment Prediction')
            plt.ylabel('Importance')
            plt.xticks(rotation=45)
            st.pyplot(fig)

            # Recommendations based on prediction
            st.subheader("Recommendations")
            if prediction[0] == "Lost":
                st.write("""
                - Consider a re-engagement campaign
                - Offer special "win-back" discounts
                - Survey to understand reasons for inactivity
                """)
            elif prediction[0] == "Risk":
                st.write("""
                - Implement retention strategies
                - Personalized offers based on past purchases
                - Increase communication frequency
                """)
            else:  # Loyal
                st.write("""
                - Enroll in loyalty program if not already
                - Offer exclusive early access to new products
                - Consider for VIP customer segment
                """)

    elif page == "Churn Prediction":
        st.header("Customer Churn Prediction")

        from sklearn.linear_model import LogisticRegression

        # Define churn based on recency only (simpler definition)
        def calculate_churn_label(row):
            # Inactive for 6 months
            if row['Recency_Days'] > 180:  # More than 6 months inactive
                return 1  # Churned
            return 0  # Not churned

        # Create churn labels
        rfm_seg['Churn'] = rfm_seg.apply(calculate_churn_label, axis=1)

        # Prepare features for modeling - using just basic RFM metrics
        features = ['Recency_Days', 'Frequency', 'Monetary']
        X = rfm_seg[features]
        y = rfm_seg['Churn']

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Split data with larger test size
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42
        )

        # Train Logistic Regression model (simpler than Random Forest)
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # # Train Random Forest model
        # rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        # rf_model.fit(X_train, y_train)

        # # Model performance
        # train_pred = rf_model.predict(X_train)
        # test_pred = rf_model.predict(X_test)

        # # Display model performance
        # st.subheader("Model Performance")
        # col1, col2 = st.columns(2)

        # with col1:
        #     st.metric("Training Accuracy",
        #               f"{accuracy_score(y_train, train_pred):.2%}")
        # with col2:
        #     st.metric("Testing Accuracy",
        #               f"{accuracy_score(y_test, test_pred):.2%}")

        # # Feature importance
        # importance_df = pd.DataFrame({
        #     'Feature': features,
        #     'Importance': rf_model.feature_importances_
        # }).sort_values('Importance', ascending=False)

        # # Display model performance metrics
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred_test)

        st.subheader("Model Performance")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Training Accuracy", f"{train_accuracy:.1%}")
        with col2:
            st.metric("Testing Accuracy", f"{test_accuracy:.1%}")

        # Feature coefficients from logistic regression
        st.subheader("Feature Coefficients")
        fig, ax = plt.subplots(figsize=(10, 4))
        features = ['Recency', 'Frequency', 'Monetary']
        coef_values = model.coef_[0]

        bars = ax.bar(features, coef_values, color='#386641')
        plt.title('Feature Coefficients (Logistic Regression)')
        plt.xticks(rotation=45)

        # Add data labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom' if height >= 0 else 'top')

        ax.yaxis.set_ticks([])  # Remove y-axis ticks
        st.pyplot(fig)

        # Prediction interface
        st.subheader("Predict Customer Churn")
        st.write("Enter customer metrics to predict churn probability:")

        col1, col2, col3 = st.columns(3)

        with col1:
            recency = st.number_input("Days Since Last Purchase",
                                      min_value=0,
                                      max_value=1000,
                                      value=100)
        with col2:
            frequency = st.number_input("Number of Purchases",
                                        min_value=0,
                                        max_value=100,
                                        value=5)
        with col3:
            monetary = st.number_input("Total Spend Amount (₦)",
                                       min_value=0,
                                       max_value=1000000,
                                       value=10000)

        if st.button("Predict Churn Probability"):
            try:
                # Prepare input data - only using the three features we trained with
                input_data = np.array([[recency, frequency, monetary]])
                input_scaled = scaler.transform(input_data)

                # Make prediction
                churn_prob = model.predict_proba(input_scaled)[0][1]
                is_churning = churn_prob > 0.5
            except ValueError as e:
                st.error(f"Error making prediction: {str(e)}")
                st.stop()

            # Display results
            st.subheader("Prediction Results")

            # Create a gauge-like visualization for churn probability
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar([0], [churn_prob],
                   color='#386641' if not is_churning else '#FF0000')
            ax.set_ylim(0, 1)
            ax.set_xlim(-0.5, 0.5)
            plt.title('Churn Probability')

            # Add probability label
            ax.text(0, churn_prob/2, f'{churn_prob:.1%}',
                    ha='center', va='center',
                    color='white', fontsize=12, fontweight='bold')

            # Remove axes
            ax.set_xticks([])
            ax.set_yticks([])
            st.pyplot(fig)

            # Display prediction message
            if is_churning:
                st.error("⚠️ High risk of churn! Recommended actions:")
                st.write("""
                - Implement immediate retention strategies
                - Send personalized re-engagement emails
                - Offer special discounts or promotions
                - Conduct customer satisfaction survey
                """)
            else:
                st.success("✅ Low risk of churn! Recommended actions:")
                st.write("""
                - Continue regular engagement
                - Consider loyalty program enrollment
                - Cross-sell/upsell opportunities
                - Gather feedback for improvement
                """)

            # Show feature contributions
            st.subheader("Feature Values")
            feature_contributions = pd.DataFrame({
                'Feature': ['Recency (Days)', 'Frequency (Purchases)', 'Monetary Value (₦)'],
                'Raw Value': input_data[0],
                'Scaled Value': input_scaled[0],
                'Coefficient': model.coef_[0]
            })
            st.dataframe(feature_contributions.style.format({
                'Raw Value': '{:.0f}',
                'Scaled Value': '{:.2f}',
                'Coefficient': '{:.3f}'
            }))

    elif page == "Recommendations":
        st.header("Product Recommendations — Nearest Neighbors")
        st.write("Recommend products based on similar customers' purchase history. Uses Items sold, Product(s) and Date to weight recent purchases.")

        # UI controls
        tau = st.slider('Recency decay (days, larger = longer memory)',
                        min_value=30, max_value=2000, value=365, step=30)
        n_neighbors = st.number_input(
            'Number of similar customers to consider', min_value=1, max_value=50, value=5)
        n_recs = st.number_input(
            'Number of product recommendations', min_value=1, max_value=20, value=5)

        @st.cache_data
        def build_recommender(trans_df, tau_days=365):
            df = trans_df.copy()
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            latest = df['Date'].max()
            df['days_diff'] = (latest - df['Date']).dt.days
            df['recency_weight'] = np.exp(-df['days_diff'] / float(tau_days))

            # Weighted items sold by recency
            # Ensure Items sold is numeric
            df['Items sold'] = pd.to_numeric(
                df['Items sold'], errors='coerce').fillna(0)
            df['weighted_items'] = df['Items sold'] * df['recency_weight']

            # Aggregate to customer x product weighted counts
            cust_prod = df.groupby(['Customer_ID', 'Product(s)'])[
                'weighted_items'].sum().unstack(fill_value=0)

            # Build sparse matrix
            mat = csr_matrix(cust_prod.values)

            # Fit NearestNeighbors
            nn = NearestNeighbors(metric='cosine', algorithm='brute')
            nn.fit(mat)

            customers = cust_prod.index.tolist()
            products = cust_prod.columns.tolist()
            return nn, mat, customers, products, cust_prod

        # Require at least some rows
        if trans.shape[0] == 0:
            st.info('Transaction dataset is empty — cannot build recommendations.')
        else:
            nn_model, nn_mat, cust_list, prod_list, cust_prod_df = build_recommender(
                trans, tau)

            # Select customer
            sel_customer = st.selectbox(
                'Pick a customer to recommend for', options=cust_list)

            if st.button('Generate Recommendations'):
                if sel_customer not in cust_list:
                    st.warning(
                        'Selected customer not in transactions — showing top popular products instead.')
                    top_products = (trans.groupby('Product(s)')[
                                    'Items sold'].sum().sort_values(ascending=False).head(n_recs))
                    st.table(top_products.reset_index().rename(
                        columns={'Items sold': 'TotalItemsSold'}))
                else:
                    idx = cust_list.index(sel_customer)
                    # kneighbors returns distances and neighbor indices
                    distances, indices = nn_model.kneighbors(
                        nn_mat[idx], n_neighbors=n_neighbors+1)
                    # distances shape (1, k+1)
                    distances = distances.flatten()
                    indices = indices.flatten()

                    # remove self if present (distance zero)
                    mask = indices != idx
                    neigh_idx = indices[mask]
                    neigh_dist = distances[mask]

                    if neigh_idx.size == 0:
                        st.info(
                            'No similar customers found — showing popular products instead.')
                        top_products = (trans.groupby('Product(s)')[
                                        'Items sold'].sum().sort_values(ascending=False).head(n_recs))
                        st.table(top_products.reset_index().rename(
                            columns={'Items sold': 'TotalItemsSold'}))
                    else:
                        # similarity = 1 - distance
                        sim = 1 - neigh_dist

                        # Aggregate neighbor product vectors weighted by similarity
                        neighbor_matrix = nn_mat[neigh_idx].toarray()
                        weights = sim.reshape(-1, 1)
                        scored = (neighbor_matrix * weights).sum(axis=0)

                        # Build product score dataframe
                        prod_scores = pd.DataFrame(
                            {'Product': prod_list, 'Score': scored})

                        # Diagnostics: if all scores are zero, show debug info
                        if np.allclose(scored, 0):
                            st.warning(
                                'All product scores are zero — running diagnostics')
                            try:
                                cust_row = cust_prod_df.loc[sel_customer]
                                st.write('Selected customer weighted purchase sum:', float(
                                    cust_row.sum()))
                            except Exception:
                                st.write(
                                    'Could not locate selected customer in customer-product matrix')

                            try:
                                neigh_sums = neighbor_matrix.sum(axis=1)
                                st.write(
                                    'Neighbor weighted purchase sums:', neigh_sums.tolist())
                                st.write('Neighbor similarities:',
                                         sim.tolist())
                            except Exception:
                                st.write(
                                    'Could not compute neighbor diagnostics')

                            st.write('Top products by raw score (sample):')
                            st.dataframe(prod_scores.sort_values(
                                'Score', ascending=False).head(20))

                            try:
                                st.write(
                                    'Customer-product rows for selected neighbors:')
                                st.dataframe(
                                    cust_prod_df.iloc[neigh_idx].head())
                            except Exception:
                                pass

                        # Exclude products the customer already has
                        cust_row = cust_prod_df.loc[sel_customer]
                        purchased_mask = cust_row > 0
                        recommendations = prod_scores.loc[~prod_scores['Product'].isin(
                            cust_row[purchased_mask].index)]

                        recommendations = recommendations.sort_values(
                            'Score', ascending=False).head(n_recs)

                        st.subheader('Recommended Products')
                        if recommendations.empty:
                            st.info(
                                'No new product recommendations available for this customer.')
                        else:
                            st.table(recommendations.reset_index(drop=True))
                            # Download option
                            csv = recommendations.to_csv(index=False)
                            st.download_button('Download recommendations CSV', data=csv,
                                               file_name=f'recommendations_{sel_customer}.csv', mime='text/csv')

else:
    st.error(
        "Please ensure the required data files are available in the correct location.")
