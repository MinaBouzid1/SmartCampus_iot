# 🧠 Smart Campus - Module IA Python

## 📋 Description
Module Python d'Intelligence Artificielle pour le système Smart Campus IoT. Ce module effectue :
- **Prédictions énergétiques** pour les 3 prochaines heures
- **Détection d'anomalies** en temps réel
- **Apprentissage automatique continu** des données du campus

## 🚀 Fonctionnalités

### 🔮 Prédictions
- Prédit la consommation énergétique (kWh) pour les 3 prochaines heures
- Basé sur : température, humidité, CO2, luminosité, occupation, heure, jour
- Recommandations adaptatives : "OPTIMISATION" ou "CONSOMMATION NORMALE"

### 🚨 Détection d'Anomalies
- Détecte les comportements inhabituels avec Isolation Forest
- Types d'anomalies détectées :
  - Température anormale (>28°C ou <18°C)
  - CO2 élevé (>1000 ppm)
  - Humidité extrême (>70% ou <30%)
- Sévérité adaptative : HIGH ou MEDIUM

### 🔄 Apprentissage Continu
- **Auto-entraînement** : Démarre après 50 points de données
- **Amélioration continue** : Ré-entraînement tous les 200 points
- **Persistance** : Sauvegarde automatique des modèles (.pkl)

## 📁 Structure des Fichiers

```
smartcampus_ai/
│
├── smartcampus_ai.py          # Script principal Python
├── smartcampus_model.pkl      # Modèle RandomForest (prédictions)
├── smartcampus_scaler.pkl     # Scaler StandardScaler
├── smartcampus_anomaly.pkl    # Modèle IsolationForest (anomalies)
├── requirements.txt           # Dépendances Python
└── README.md                  # Ce fichier
```

## ⚙️ Installation

### 1. Prérequis
- Python 3.8+
- Accès Internet (MQTT broker)

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```


### 3. Lancer le module IA
```bash
python smartcampus_ai.py
```

## 🔌 Configuration MQTT

### Topics utilisés :
- **Abonné** : `smartcampus/ai/train` → Reçoit les données pour entraînement
- **Publication** :
  - `smartcampus/ai/predictions` → Envoie les prédictions
  - `smartcampus/ai/anomalies` → Envoie les anomalies détectées

### Broker MQTT :
- **Broker** : `broker.hivemq.com`
- **Port** : 1883
- **Protocole** : MQTT v5

## 🧮 Algorithmes Utilisés

### 1. Random Forest Regressor
- **Objectif** : Prédire la consommation énergétique
- **Arbres** : 100 estimateurs
- **Features** : 7 variables d'entrée
- **Cible simulée** : 
  ```
  énergie = (occupation * 0.4) + 
            (temp_excédent * 0.3) + 
            (co2_excédent * 0.2) + 
            (luminosité * 0.1)
  ```

### 2. Isolation Forest
- **Objectif** : Détecter les anomalies
- **Contamination** : 5% (seuil d'anomalie)
- **Principe** : Isole les points anormaux en moins de partitions

### 3. Standard Scaler
- **Objectif** : Normaliser les features
- **Méthode** : (x - mean) / std
- **Important** : Même scaler pour entraînement et prédiction

## 📊 Flux de Données

```
Capteurs MQTT
     ↓
Données brutes (JSON)
     ↓
Prétraitement & Validation
     ↓
[Si 50+ points] → Entraînement des modèles
     ↓
Prédictions (3h futures)
     ↓
Détection d'anomalies
     ↓
Publication MQTT
```

## 💾 Persistance des Modèles

Les modèles sont automatiquement sauvegardés dans 3 fichiers `.pkl` :

### Format de sauvegarde :
```python
# Sauvegarde
pickle.dump(model, open('smartcampus_model.pkl', 'wb'))

# Chargement
model = pickle.load(open('smartcampus_model.pkl', 'rb'))
```

### Fichiers :
1. **smartcampus_model.pkl** : RandomForestRegressor entraîné
2. **smartcampus_scaler.pkl** : StandardScaler (normalisation)
3. **smartcampus_anomaly.pkl** : IsolationForest (détection)

## 🎯 Logique de Prédiction

### Features d'entrée :
1. `hour` : Heure de la journée (0-23)
2. `day` : Jour de la semaine (0-6)
3. `temp` : Température actuelle (°C)
4. `hum` : Humidité relative (%)
5. `co2` : Concentration CO2 (ppm)
6. `lux` : Luminosité (lux)
7. `occ` : Occupation (personnes)

### Cible simulée :
```python
énergie = (
    occupation * 0.4 + 
    max(0, température - 24) * 0.3 + 
    max(0, co2 - 800) / 100 * 0.2 +
    luminosité / 1000 * 0.1
)
```

## ⚡ Performance

### Entraînement :
- **Minimum** : 50 points de données
- **Optimisation** : Ré-entraînement tous les 200 points
- **Mémoire** : Conserve 2000 points max (FIFO)

### Prédiction :
- **Fréquence** : Toutes les 30 secondes
- **Latence** : < 100ms
- **Précision** : Amélioration continue avec plus de données

## 🚨 Alertes & Anomalies

### Seuils de détection :
- **Température** : <18°C ou >28°C
- **CO2** : >1000 ppm
- **Humidité** : <30% ou >70%

### Scores d'anomalie :
- **Normal** : score > -0.5
- **Moyenne** : -0.7 < score ≤ -0.5
- **Haute** : score ≤ -0.7

## 🔧 Dépannage

### Problèmes courants :

1. **"Modèle non entraîné"**
   - Attendre plus de données (50 points min)
   - Vérifier la connexion MQTT

2. **Erreur pickle**
   - Supprimer les fichiers `.pkl` et redémarrer
   - Vérifier la compatibilité Python 3.8+

3. **Connexion MQTT échouée**
   - Vérifier le firewall
   - Tester avec `ping broker.hivemq.com`

### Logs de débogage :
```bash
# Niveau de détail
python smartcampus_ai.py 2>&1 | grep -E "(✅|⚠️|❌|🧠|📊)"
```

## 📈 Évolution Future

### Améliorations possibles :
1. **Plus de features** :
   - Données météo externes
   - Calendrier académique
   - Événements spéciaux

2. **Modèles avancés** :
   - LSTM pour séries temporelles
   - XGBoost pour meilleure précision
   - AutoML pour optimisation automatique

3. **Monitoring** :
   - Dashboard de performance IA
   - Métriques détaillées (R², MSE, précision)
   - Alertes sur dérive du modèle

## 👥 Auteurs
- **Bouzid Mina**
- **Houzane Ikrame** 
- Module : IoT & Applications - LSI S3
- Année : 2025/2026


## 🏁 Démarrage Rapide

```bash
# 1. Installer
pip install paho-mqtt numpy pandas scikit-learn

# 2. Lancer
python smartcampus_ai.py

# 3. Vérifier
✅ Connecté au broker MQTT (code 0)
✅ Système IA prêt ! En attente de données...
```

**Note** : Les premières prédictions apparaîtront après 50 points de données reçus.