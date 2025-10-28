import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Model Assets ---
# Assumes the joblib files are in the same directory (the 'loan' folder)
try:
    GBC_MODEL = joblib.load('loan_prediction_gbc_model.joblib')
    SCALER = joblib.load('loan_prediction_scaler.joblib')
except FileNotFoundError:
    st.error("Error: Model or Scaler files not found. Ensure 'loan_prediction_gbc_model.joblib' and 'loan_prediction_scaler.joblib' are in the same folder.")
    st.stop()


# --- 2. Hardcoded Preprocessing Logic (CRITICAL: Must Match Training) ---

# All 44 Final Feature Columns (Exact order is critical for prediction)
FINAL_COLUMNS = [
    'loan_amount', 'interest_rate_spread', 'upfront_charges', 'term', 'property_value',
    'income', 'credit_score', 'age', 'ltv', 'high_interest_rate', 'senior_age',
    'loan_limit_ncf', 'gender_Joint', 'gender_Male', 'gender_Sex Not Available',
    'approv_in_adv_pre', 'loan_type_type2', 'loan_type_type3', 'loan_purpose_p2',
    'loan_purpose_p3', 'loan_purpose_p4', 'credit_worthiness_l2', 'open_credit_opc',
    'business_or_commercial_nob/c', 'neg_ammortization_not_neg', 'interest_only_not_int',
    'lump_sum_payment_not_lpsm', 'construction_type_sb', 'occupancy_type_pr',
    'occupancy_type_sr', 'secured_by_land', 'total_units_2U', 'total_units_3U',
    'total_units_4U', 'credit_type_CRIF', 'credit_type_EQUI', 'credit_type_EXP',
    'co-applicant_credit_type_EXP', 'submission_of_application_to_inst', 'region_North-East',
    'region_central', 'region_south', 'security_type_direct', 'DTIR_engineered'
]

# Numerical Columns that were scaled (used for the SCALER object)
# This list now correctly includes 'DTIR_engineered' and all other 11 numerical features.
NUMERICAL_COLS_FOR_SCALING = [
    'loan_amount', 'interest_rate_spread', 'upfront_charges', 'term', 'property_value',
    'income', 'credit_score', 'age', 'ltv', 'high_interest_rate', 'senior_age', 'DTIR_engineered'
]

# Function to transform the 'age' column (Matches training logic)
def age_to_midpoint(age_range):
    if age_range == '<25':
        return 20.0
    elif age_range == '>74':
        return 80.0
    else:
        try:
            lower, upper = map(int, age_range.split('-'))
            return (lower + upper) / 2
        except:
            return 39.5 # Safe fallback (median midpoint)

# --- 3. Streamlit Interface ---
st.set_page_config(page_title="Loan Repayment Predictor", layout="wide")
st.title("🏦 Loan Repayment Status Predictor")
st.markdown("Enter the applicant details below to predict the loan status (0=Approved/Repaid, 1=Denied/Defaulted).")

# Create three columns for better layout
col1, col2, col3 = st.columns(3)

# Dictionary to store user inputs
user_input = {}

# --- Input Collection (Grouped by type) ---

with col1:
    st.header("Financial & Numerical Data")
    user_input['loan_amount'] = st.number_input("Loan Amount ($)", min_value=10000, value=250000, step=1000)
    user_input['property_value'] = st.number_input("Property Value ($)", min_value=10000, value=350000, step=1000)
    user_input['income'] = st.number_input("Applicant Income ($/month)", min_value=1000, value=6000, step=100)
    user_input['credit_score'] = st.number_input("Credit Score", min_value=300, max_value=1000, value=750, step=1)
    user_input['interest_rate_spread'] = st.slider("Interest Rate Spread", min_value=-1.0, max_value=2.0, value=0.5, step=0.001)
    user_input['upfront_charges'] = st.number_input("Upfront Charges ($)", min_value=0.0, value=2500.0, step=100.0)
    user_input['term'] = st.selectbox("Loan Term (Months)", options=[180, 360], index=1)
    user_input['ltv'] = st.slider("Loan-to-Value (LTV) Ratio (%)", min_value=0.0, max_value=150.0, value=70.0, step=0.1)
    user_input['senior_age'] = st.radio("Is Applicant Senior Age (>=65)?", options=[0, 1], index=0, format_func=lambda x: 'Yes' if x == 1 else 'No')
    user_input['high_interest_rate'] = st.radio("High Interest Rate Applied?", options=[0, 1], index=0, format_func=lambda x: 'Yes' if x == 1 else 'No')


with col2:
    st.header("Applicant & Credit Info")
    user_input['gender'] = st.selectbox("Gender", options=['Male', 'Female', 'Joint', 'Sex Not Available'])
    user_input['age'] = st.selectbox("Age Range", options=['<25', '25-34', '35-44', '45-54', '55-64', '65-74', '>74'])
    user_input['credit_type'] = st.selectbox("Credit Type (Applicant)", options=['CIB', 'CRIF', 'EXP', 'EQUI'])
    user_input['co-applicant_credit_type'] = st.selectbox("Credit Type (Co-Applicant)", options=['CIB', 'EXP'])
    user_input['credit_worthiness'] = st.selectbox("Credit Worthiness", options=['l1', 'l2'])
    user_input['open_credit'] = st.selectbox("Open Credit", options=['nopc', 'opc'])
    user_input['approv_in_adv'] = st.selectbox("Approval in Advance", options=['nopre', 'pre'])
    user_input['submission_of_application'] = st.selectbox("Submission Method", options=['not_inst', 'to_inst'])
    
    st.header("Loan Details")
    user_input['loan_type'] = st.selectbox("Loan Type", options=['type1', 'type2', 'type3'])
    user_input['loan_purpose'] = st.selectbox("Loan Purpose", options=['p1', 'p2', 'p3', 'p4'])
    user_input['loan_limit'] = st.selectbox("Loan Limit", options=['cf', 'ncf'])
    user_input['business_or_commercial'] = st.selectbox("Business or Commercial", options=['nob/c', 'b/c'])


with col3:
    st.header("Property & Structure")
    user_input['construction_type'] = st.selectbox("Construction Type", options=['sb', 'mf'])
    user_input['occupancy_type'] = st.selectbox("Occupancy Type", options=['pr', 'sr', 'ir'])
    user_input['secured_by'] = st.selectbox("Secured By", options=['home', 'land'])
    user_input['total_units'] = st.selectbox("Total Units", options=['1U', '2U', '3U', '4U'])
    user_input['region'] = st.selectbox("Region", options=['North', 'North-East', 'central', 'south'])
    user_input['security_type'] = st.selectbox("Security Type", options=['direct', 'indirect'])
    
    st.header("Amortization Options")
    user_input['neg_ammortization'] = st.selectbox("Negative Ammortization", options=['not_neg', 'neg_amm'])
    user_input['interest_only'] = st.selectbox("Interest Only", options=['not_int', 'int_only'])
    user_input['lump_sum_payment'] = st.selectbox("Lump Sum Payment", options=['not_lpsm', 'lpsm'])

# --- 4. Prediction Logic ---
if st.button("Predict Loan Status", type="primary"):
    
    # 4.1. Create Input DataFrame
    # The columns in this input_df are the original columns, except the dropped ones.
    input_df = pd.DataFrame([user_input])
    
    # 4.2. Age Transformation 
    input_df['age'] = input_df['age'].apply(age_to_midpoint)

    # 4.3. Feature Engineering (DTIR_engineered)
    epsilon = 1e-6
    input_df['DTIR_engineered'] = input_df['loan_amount'] / (input_df['income'] + epsilon)
    
    # 4.4. One-Hot Encoding
    categorical_cols = input_df.select_dtypes(include=['object']).columns.tolist()
    input_df_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)

    # 4.5. Align Columns (CRITICAL STEP)
    # Create an empty DataFrame with the model's expected columns
    X_pred = pd.DataFrame(0, index=[0], columns=FINAL_COLUMNS)
    
    # Fill in the values from the user's input, matching the column names
    for col in input_df_encoded.columns:
        if col in X_pred.columns:
            X_pred[col] = input_df_encoded[col].iloc[0]

    # 4.6. Feature Scaling
    # Scale only the designated numerical columns using the loaded SCALER
    X_pred_scaled = X_pred.copy()
    X_pred_scaled[NUMERICAL_COLS_FOR_SCALING] = SCALER.transform(X_pred_scaled[NUMERICAL_COLS_FOR_SCALING])

    # CRITICAL FIX: Ensure no NaNs or Infs remain after scaling
    X_pred_scaled = pd.DataFrame(np.nan_to_num(X_pred_scaled.values, nan=0.0, posinf=1e5, neginf=-1e5), columns=X_pred_scaled.columns)

    # 4.7. Predict
    prediction = GBC_MODEL.predict(X_pred_scaled)[0]
    
    # 4.8. Display Output
    st.divider()
    if prediction == 0:
        st.success("✅ Prediction: Loan Status **0** (Likely **Approved/Repaid**)")
        st.balloons()
    else:
        st.error("🚨 Prediction: Loan Status **1** (Likely **Denied/Defaulted**)")