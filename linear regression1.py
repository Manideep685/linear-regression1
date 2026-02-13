import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler ,LabelEncoder
from sklearn.metrics import mean_squared_error ,r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("StudentPerformanceFactors.csv")

for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])


features = [
    'Hours_Studied','Attendance','Parental_Involvement',
    'Access_to_Resources','Extracurricular_Activities',
    'Sleep_Hours','Previous_Scores','Motivation_Level',
    'Gender','Internet_Access','Tutoring_Sessions',
    'Family_Income','Teacher_Quality','School_Type',
    'Peer_Influence','Physical_Activity',
    'Learning_Disabilities','Parental_Education_Level',
    'Distance_from_Home'
]

x = df[features]
y = df['Exam_Score']

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

x_train , x_test ,y_train ,y_test = train_test_split(x_scaled, y, test_size=0.2, random_state = 42)

model = LinearRegression()
model.fit(x_train , y_train)

y_pred = model.predict(x_test)

mse = mean_squared_error(y_test , y_pred)
r2 = r2_score(y_test , y_pred)

print(mse)
print(r2)

plt.figure(figsize=(6,5))
plt.scatter(y_test,y_pred ,color ='black')
plt.xlabel('Actual Score')
plt.ylabel('Predicted Score')
plt.title('Decision Tree Regression')
plt.show()

try :
    user_input = [[
        float(input("Hours Studied: ")),
        float(input("Attendance: ")),
        float(input("Parental Involvement (0=Low,1=Medium,2=High): ")),
        float(input("Access to Resources (0=Low,1=Medium,2=High): ")),
        int(input("Extracurricular Activities (0=No,1=Yes): ")),
        float(input("Sleep Hours: ")),
        float(input("Previous Scores: ")),
        float(input("Motivation Level (0=Low,1=Medium,2=High): ")),
        int(input("Gender (0=Female,1=Male): ")),
        int(input("Internet Access (0=No,1=Yes): ")),
        float(input("Tutoring Sessions: ")),
        float(input("Family Income: ")),
        float(input("Teacher Quality: ")),
        int(input("School Type: ")),
        float(input("Peer Influence: ")),
        float(input("Physical Activity: ")),
        float(input("Learning Disabilities: ")),
        int(input("Parental Education Level: ")),
        float(input("Distance from Home: "))
    ]]

    user_df = scaler.transform(user_input)
    prediction = model.predict(user_df)
    print(f"result :{prediction [0]: .2f}")

except Exception as e :
    print(e)