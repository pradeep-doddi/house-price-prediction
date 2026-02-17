# House Price Prediction

This project builds a machine learning model to predict house prices based on property features such as size, number of rooms, and location.
The model uses Linear Regression and follows a complete machine learning pipeline including data cleaning, preprocessing, training, and evaluation.


## Technologies Used


- Python  
- Pandas  
- NumPy  
- Scikit-learn  

## Project Workflow

1. Load housing dataset  
2. Handle missing values using median imputation  
3. Convert categorical features using one-hot encoding  
4. Split data into training and testing sets  
5. Train Linear Regression model  
6. Evaluate model using MSE and R² score  


## How to Run

1. Create virtual environment  
   python -m venv venv 
2. Activate environment  
   venv\Scripts\activate  

3. Install dependencies  
   pip install -r requirements.txt  

4. Run project  
   python house_price_prediction.py 
## Output
The program prints Mean Squared Error (MSE) and R² Score indicating model performance.