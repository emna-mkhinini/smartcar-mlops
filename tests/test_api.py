import requests


URL = "http://127.0.0.1:8000"


def main():

    # 1. Verifier que l'API fonctionne

    print("===== TEST HEALTH =====")

    r = requests.get(URL + "/health")

    print("GET /health ->", r.status_code, r.json())


    # 2. Tester la premiere voiture

    print("\n===== TEST VOITURE 1 =====")

    voiture1 = {
        "name": "Hyundai Verna",
        "year": 2018,
        "km_driven": 65000,
        "fuel": "Diesel",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner"
    }

    r = requests.post(
        URL + "/predict",
        json=voiture1
    )

    print("POST /predict ->", r.status_code)
    print("Resultat :", r.json())


    # 3. Tester une deuxieme voiture

    print("\n===== TEST VOITURE 2 =====")

    voiture2 = {
        "name": "Maruti Swift",
        "year": 2012,
        "km_driven": 120000,
        "fuel": "Petrol",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "Second Owner"
    }

    r = requests.post(
        URL + "/predict",
        json=voiture2
    )

    print("POST /predict ->", r.status_code)
    print("Resultat :", r.json())


    # 4. Tester une erreur volontaire

    print("\n===== TEST DONNEES INVALIDES =====")

    mauvaise_voiture = dict(
        voiture1,
        year="abc"
    )

    r = requests.post(
        URL + "/predict",
        json=mauvaise_voiture
    )

    print("POST /predict ->", r.status_code)

    print("Message :", r.json()["detail"][0]["msg"])


if __name__ == "__main__":
    main()