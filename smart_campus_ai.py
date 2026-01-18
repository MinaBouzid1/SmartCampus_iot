import paho.mqtt.client as mqtt
import json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
import pickle
import os
import time

# Configuration MQTT
BROKER = "broker.hivemq.com"
PORT = 1883
TRAIN_TOPIC = "smartcampus/ai/train"
PRED_TOPIC = "smartcampus/ai/predictions"
ANOM_TOPIC = "smartcampus/ai/anomalies"

MODEL_FILE = "smartcampus_model.pkl"
SCALER_FILE = "smartcampus_scaler.pkl"
ANOMALY_FILE = "smartcampus_anomaly.pkl"

class SmartCampusAI:
    def __init__(self):
        self.data = []
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.anomaly_detector = IsolationForest(contamination=0.05, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.load_model()
        self.last_publish = 0

    def load_model(self):
        """Charge les modèles depuis les fichiers pickle"""
        try:
            if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE) and os.path.exists(ANOMALY_FILE):
                with open(MODEL_FILE, 'rb') as f:
                    self.model = pickle.load(f)
                with open(SCALER_FILE, 'rb') as f:
                    self.scaler = pickle.load(f)
                with open(ANOMALY_FILE, 'rb') as f:
                    self.anomaly_detector = pickle.load(f)
                self.is_trained = True
                print("✅ Modèles chargés depuis les fichiers !")
            else:
                print("⚠️ Pas de modèles sauvegardés. Entraînement nécessaire.")
        except Exception as e:
            print(f"⚠️ Erreur chargement modèles: {e}. Nouveau modèle sera créé.")
            self.is_trained = False

    def save_model(self):
        """Sauvegarde les modèles dans des fichiers pickle"""
        try:
            with open(MODEL_FILE, 'wb') as f:
                pickle.dump(self.model, f)
            with open(SCALER_FILE, 'wb') as f:
                pickle.dump(self.scaler, f)
            with open(ANOMALY_FILE, 'wb') as f:
                pickle.dump(self.anomaly_detector, f)
            print("💾 Modèles sauvegardés avec succès !")
        except Exception as e:
            print(f"❌ Erreur sauvegarde: {e}")

    def add_data(self, payload, client):
        """Ajoute les données reçues et déclenche l'entraînement si nécessaire"""
        try:
            zone = payload.get('zone', 'unknown')
            sensors = payload.get('sensors', {})
            now = datetime.now()
            
            row = {
                'zone': zone,
                'hour': now.hour,
                'day': now.weekday(),
                'temp': float(sensors.get('temperature', 20)),
                'hum': float(sensors.get('humidity', 50)),
                'co2': float(sensors.get('co2', 400)),
                'lux': float(sensors.get('luminosity', 300)),
                'occ': float(sensors.get('occupation', 0)),
                'timestamp': now.isoformat()
            }
            
            self.data.append(row)
            if len(self.data) > 2000:
                self.data = self.data[-2000:]

            print(f"📊 Ajouté : {zone} ({len(self.data)} points)")

            # Entraîner dès 50 points
            if len(self.data) >= 50 and not self.is_trained:
                self.train(client)
            
            # Re-entraîner tous les 200 points pour améliorer
            elif len(self.data) % 200 == 0 and self.is_trained:
                print("🔄 Ré-entraînement pour amélioration...")
                self.train(client)

            # Publication toutes les 30s après entraînement
            if self.is_trained and time.time() - self.last_publish > 30:
                self.publish_predictions(payload, client)

        except Exception as e:
            print(f"❌ Erreur ajout données : {e}")
            import traceback
            traceback.print_exc()

    def train(self, client):
        """Entraîne les modèles de prédiction et de détection d'anomalies"""
        try:
            print("🧠 Entraînement des modèles...")
            df = pd.DataFrame(self.data)
            
            # Préparer les features
            X = df[['hour', 'day', 'temp', 'hum', 'co2', 'lux', 'occ']].values
            
            # Créer la cible (consommation énergétique simulée)
            y = (df['occ'] * 0.4 + 
                 np.where(df['temp'] > 24, (df['temp']-24)*0.3, 0) + 
                 np.where(df['co2'] > 800, (df['co2']-800)/100*0.2, 0) +
                 df['lux'] / 1000 * 0.1)
            
            # Normaliser les features
            X_scaled = self.scaler.fit_transform(X)
            
            # Entraîner le modèle de prédiction
            self.model.fit(X_scaled, y)
            
            # Entraîner le détecteur d'anomalies
            self.anomaly_detector.fit(X_scaled)
            
            self.is_trained = True
            self.save_model()
            
            print(f"✅ Entraînement terminé ! ({len(self.data)} points utilisés)")
            
            # Publication immédiate après entraînement
            if self.data:
                self.publish_predictions(self.data[-1], client)
                
        except Exception as e:
            print(f"❌ Erreur entraînement : {e}")
            import traceback
            traceback.print_exc()

    def publish_predictions(self, payload, client):
        """Publie les prédictions et anomalies sur MQTT"""
        try:
            result = self.predict(payload)
            
            if "error" not in result:
                # Publier les prédictions
                client.publish(PRED_TOPIC, json.dumps(result))
                
                # Publier les anomalies
                client.publish(ANOM_TOPIC, json.dumps(result))
                
                self.last_publish = time.time()
                print(f"📤 Prédictions publiées ! ({len(result['predictions'])} prédictions)")
                
        except Exception as e:
            print(f"❌ Erreur publication : {e}")
            import traceback
            traceback.print_exc()

    def predict(self, payload):
        """Génère des prédictions énergétiques et détecte les anomalies"""
        if not self.is_trained:
            return {"error": "Modèle non entraîné. En attente de données..."}

        try:
            sensors = payload.get('sensors', {})
            zone = payload.get('zone', 'unknown')
            now = datetime.now()
            
            # Prédictions pour les 3 prochaines heures
            predictions = []
            for i in range(1, 4):
                future_time = now + timedelta(hours=i)
                future_hour = future_time.hour
                future_day = future_time.weekday()
                
                # Features pour la prédiction
                features = np.array([[
                    future_hour,
                    future_day,
                    float(sensors.get('temperature', 20)),
                    float(sensors.get('humidity', 50)),
                    float(sensors.get('co2', 400)),
                    float(sensors.get('luminosity', 300)),
                    float(sensors.get('occupation', 0))
                ]])
                
                X_scaled = self.scaler.transform(features)
                pred_energy = float(self.model.predict(X_scaled)[0])
                
                predictions.append({
                    "heure": f"{future_hour:02d}:00",
                    "energie_predite_kwh": round(max(0, pred_energy), 2),
                    "recommandation": "⚠️ OPTIMISATION RECOMMANDÉE" if pred_energy > 15 else "✓ CONSOMMATION NORMALE"
                })
            
            # Détection d'anomalies sur les données actuelles
            current_features = np.array([[
                now.hour,
                now.weekday(),
                float(sensors.get('temperature', 20)),
                float(sensors.get('humidity', 50)),
                float(sensors.get('co2', 400)),
                float(sensors.get('luminosity', 300)),
                float(sensors.get('occupation', 0))
            ]])
            
            X_current_scaled = self.scaler.transform(current_features)
            anomaly_score = float(self.anomaly_detector.score_samples(X_current_scaled)[0])
            is_anomaly = self.anomaly_detector.predict(X_current_scaled)[0] == -1
            
            anomalies = []
            if is_anomaly:
                # Identifier le type d'anomalie
                temp = float(sensors.get('temperature', 20))
                co2 = float(sensors.get('co2', 400))
                hum = float(sensors.get('humidity', 50))
                
                message = []
                if temp > 28:
                    message.append(f"Température élevée ({temp}°C)")
                elif temp < 18:
                    message.append(f"Température basse ({temp}°C)")
                    
                if co2 > 1000:
                    message.append(f"CO2 élevé ({co2} ppm)")
                    
                if hum > 70:
                    message.append(f"Humidité élevée ({hum}%)")
                elif hum < 30:
                    message.append(f"Humidité basse ({hum}%)")
                
                anomalies.append({
                    "zone": zone,
                    "type": "ANOMALIE_DETECTEE",
                    "message": " | ".join(message) if message else f"Comportement inhabituel (score: {anomaly_score:.3f})",
                    "severity": "HIGH" if anomaly_score < -0.6 else "MEDIUM",
                    "timestamp": now.isoformat()
                })
            
            return {
                "timestamp": now.isoformat(),
                "predictions": predictions,
                "anomalies": anomalies
            }
            
        except Exception as e:
            print(f"❌ Erreur prédiction : {e}")
            import traceback
            traceback.print_exc()
            return {"error": f"Erreur lors de la prédiction: {str(e)}"}

# Callbacks MQTT
def on_connect(client, userdata, flags, rc, properties=None):
    print(f"✅ Connecté au broker MQTT (code {rc})")
    client.subscribe(TRAIN_TOPIC)
    print(f"📡 Abonné au topic: {TRAIN_TOPIC}")

def on_message(client, userdata, msg, properties=None):
    try:
        payload = json.loads(msg.payload.decode())
        ai.add_data(payload, client)
    except Exception as e:
        print(f"❌ Erreur traitement message : {e}")
        import traceback
        traceback.print_exc()

# Initialisation et lancement
print("=" * 60)
print("🚀 Système IA Smart Campus - Démarrage")
print("=" * 60)

ai = SmartCampusAI()

client = mqtt.Client(
    client_id="smart_campus_ai_v5",
    protocol=mqtt.MQTTv5,
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2
)

client.on_connect = on_connect
client.on_message = on_message

print("🔌 Connexion au broker MQTT...")
client.connect(BROKER, PORT, 60)

print("✅ Système IA prêt ! En attente de données...\n")
client.loop_forever()