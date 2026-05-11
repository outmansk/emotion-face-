# 🎓 Guide Complet de Soutenance : Reconnaissance d'Émotions Faciales

Ce document regroupe **absolument tout** ce dont vous avez besoin pour réussir votre présentation : comment lancer le projet, quoi dire, comment expliquer la technique, et comment créer vos diapositives.

---

## 🚀 1. Comment Lancer le Projet (Pour la Démo)

### Option Recommandée : L'Application Web (Flask)
Pour une démonstration professionnelle et fluide au jury :
1. Ouvrez un terminal dans le dossier du projet.
2. Allez dans le dossier web : `cd "orojet emotion ibtissam/emotion-webapp"`
3. Lancez le serveur : `python app.py`
4. Ouvrez votre navigateur sur : **http://localhost:5000**

---

## ⏱️ 2. Le Script de Présentation (5 à 8 minutes)

### ÉTAPE 1 : L'Introduction et la Vitrine (1 min)
*   💻 **Action :** Affichez la page d'accueil de votre application web.
*   🗣️ **Discours :** 
    > *"Bonjour à tous. J'ai le plaisir de vous présenter mon projet d'Intelligence Artificielle portant sur la reconnaissance des émotions faciales. L'objectif est de permettre à une machine d'analyser un visage et de déterminer automatiquement l'émotion ressentie parmi 7 catégories (joie, tristesse, colère, peur, surprise, dégoût, neutre). Pour rendre ce projet concret, nous l'avons déployé sous forme d'application web."*

### ÉTAPE 2 : Le Cerveau et l'Architecture (1 min)
*   💻 **Action :** Montrez la cellule Jupyter où vous importez `MobileNetV2`.
*   🗣️ **Discours :** 
    > *"Le cœur de notre système est un réseau de neurones convolutif (CNN). Pour obtenir de bons résultats rapidement, nous avons utilisé le **Transfer Learning** avec le modèle **MobileNetV2**. Au lieu de créer un réseau de zéro, nous avons pris un modèle expert en vision que nous avons ré-entraîné sur notre base de données FER-2013."*

### ÉTAPE 3 : Les Défis Techniques (1.5 min)
*   💻 **Action :** Montrez le code des **Class Weights** et le **Prétraitement OpenCV** (`app.py`).
*   🗣️ **Discours :** 
    > *"Nous avons surmonté deux défis majeurs :
    > 1. **Déséquilibre des données :** Notre dataset avait trop de visages joyeux et peu de dégoût. Nous avons utilisé des **Class Weights** pour forcer l'IA à accorder plus de poids aux émotions rares.
    > 2. **Qualité des images :** En condition réelle, la lumière est souvent mauvaise. Dans notre serveur, nous utilisons OpenCV pour égaliser l'histogramme (corriger la lumière) et appliquer un filtre Gaussien (réduire le bruit) avant l'analyse par l'IA."*

### ÉTAPE 4 : La Démonstration (1.5 min)
*   💻 **Action :** Glissez une image test sur le site et cliquez sur "Analyser".
*   🗣️ **Discours :** 
    > *"Comme vous le voyez, l'interface envoie l'image à notre serveur Flask, qui la prépare et interroge notre modèle sauvegardé. L'IA calcule les probabilités et nous renvoie instantanément l'émotion dominante."*

---

## 🧠 3. Comprendre la Technique : La liaison Flask / Modèle IA

Si le jury vous demande : *"Comment votre site web communique avec l'IA ?"*, voici l'explication parfaite.

### Le Schéma d'Architecture
```mermaid
sequenceDiagram
    participant User as 👤 Interface Web (Client)
    participant Flask as 🌐 Serveur Flask (app.py)
    participant OpenCV as 👁️ OpenCV (Traitement)
    participant TF as 🧠 TensorFlow (.h5)

    Note over TF: Au démarrage : chargement<br/>du modèle en mémoire vive.
    User->>Flask: 1. Envoie l'image (Requête HTTP POST)
    activate Flask
    Flask->>OpenCV: 2. Transmet l'image brute
    activate OpenCV
    Note over OpenCV: - Détection du visage (Haar)<br/>- Niveaux de gris<br/>- Égalisation lumière & Flou<br/>- Redimensionnement 48x48
    OpenCV-->>Flask: 3. Renvoie une Matrice (Tenseur)
    deactivate OpenCV
    Flask->>TF: 4. model.predict(matrice_48x48)
    activate TF
    Note over TF: Les neurones calculent<br/>avec les poids appris
    TF-->>Flask: 5. Renvoie les probas [0.01, 0.90...]
    deactivate TF
    Note over Flask: Associe les chiffres<br/>au dictionnaire d'émotions
    Flask-->>User: 6. Réponse format JSON (ex: Joie 90%)
    deactivate Flask
    Note over User: Affichage des barres dynamiques
```

### Explication Technique (à lire pour comprendre)
1. **Le Chargement :** Au démarrage du fichier `app.py`, la bibliothèque **TensorFlow** lit votre fichier `emotion_recognition_model.h5` et charge ses millions de poids mathématiques en mémoire vive (RAM).
2. **La Réception :** Quand l'utilisateur clique sur Analyser, le navigateur envoie l'image à l'adresse (route) `/predict` du serveur.
3. **Le Prétraitement :** L'image brute est envoyée à OpenCV pour isoler le visage, le mettre en noir et blanc, corriger la lumière, et le réduire en une matrice de nombres de 48x48.
4. **La Prédiction :** Flask envoie cette matrice à TensorFlow avec la commande `model.predict()`. Le réseau de neurones fait ses calculs et recrache un tableau de 7 chiffres (les probabilités).
5. **Le Retour :** Flask transforme ces probabilités en texte compréhensible (JSON) et les renvoie au site web qui met à jour l'écran.

---

## 🤖 4. Prompt pour générer vos Diapositives (Slides)

*Copiez ce texte et collez-le dans ChatGPT ou Claude pour qu'il vous génère le contenu exact de votre présentation PowerPoint.*

> Bonjour ! Je dois préparer ma soutenance de projet d'Intelligence Artificielle (niveau universitaire/S4) sur le thème de la **Reconnaissance d'Émotions Faciales**. La présentation durera environ 5 à 10 minutes.
> 
> Voici les détails techniques de mon projet :
> - **Objectif** : Prédire 7 émotions (Joie, Tristesse, Colère, Peur, Surprise, Dégoût, Neutre) à partir d'un visage.
> - **Données** : J'ai utilisé le dataset FER-2013.
> - **Modèle IA** : J'ai utilisé un Réseau de Neurones Convolutif (CNN). Pour être plus performant, j'ai fait du **Transfer Learning** en utilisant le modèle **MobileNetV2**. J'ai atteint une précision d'environ 67%.
> - **Défis techniques surmontés** :
>   1. *Déséquilibre des données* : J'ai utilisé des `class_weights` pendant l'entraînement pour que le modèle n'ignore pas les émotions rares (comme le dégoût).
>   2. *Qualité des images* : Pour le déploiement, j'utilise OpenCV pour égaliser l'histogramme (corriger la lumière) et flouter légèrement (réduire le bruit).
> - **Déploiement** : Le modèle (fichier .h5) est déployé sur une application web. Le backend est fait en **Flask** (Python) et l'interface utilisateur communique avec via une API JSON. La détection de visage est faite avec Haar Cascades.
> 
> **Ce que je veux :**
> Peux-tu me générer le plan détaillé de ma présentation (environ 6 à 8 slides maximum) ? 
> Pour chaque slide, je veux :
> 1. Le **Titre** de la diapositive.
> 2. Les **Bullet points** (ce qui sera écrit en résumé sur l'écran).
> 3. Le **Discours du présentateur** (ce que je dois dire à l'oral, de manière claire, convaincante et professionnelle).
> 4. Un conseil sur l'image ou le graphique à mettre sur ce slide.
> 
> Fais en sorte que le ton soit celui d'un étudiant en ingénierie qui maîtrise son sujet de bout en bout (de la data au déploiement).
