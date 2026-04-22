import requests

url = "http://127.0.0.1:8000/predict"

data = {
    "Air temperature [K]": 300,
    "Process temperature [K]": 310,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40,
    "Tool wear [min]": 10
}

response = requests.post(url, json=data)

print(response.json())