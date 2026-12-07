---
title: "NLP 2 - Stemming & Lemmatizing"
description: "Regroupe les mots de même racine avec deux techniques de preprocessing : le stemming avec NLTK et le lemmatizing avec spaCy."
show_toc: true
---

## Introduction

Tu as déjà compris les bases, et appris à faire quelques statistiques sur du texte. Dans cette ressource, nous irons plus loin dans le traitement du texte (NLP). Tu vas y découvrir deux techniques de pré-processing très importantes : le stemming et le lemmatizing.

## Objectifs

- Comprendre le stemming et savoir l'implémenter en Python
- Comprendre le lemmatizing et savoir l'implémenter en Python

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "NLP 1 - Intro to text mining & Natural Language Processing"](https://simplonco.github.io/data-nlp-1-intro-to-text-mining-natural-language-processing/)

## Stemming

Le **stemming** permet de couper des mots pour n'en garder que la racine. Le but est de valoriser ces mots dans un futur algorithme. Par exemple, faisons un FreqDist de la phrase suivante :

```python
import nltk

sentence = "He likes apples, and you like them too. We have an apple tree!"
# Nous utilisons ici la fonction FreqDist directement sur nos tokens
print(dict(nltk.FreqDist(nltk.word_tokenize(sentence))))
```

Sortie :

```text
{'He': 1, 'likes': 1, 'apples': 1, ',': 1, 'and': 1, 'you': 1, 'like': 1, 'them': 1, 'too': 1, '.': 1, 'We': 1, 'have': 1, 'an': 1, 'apple': 1, 'tree': 1, '!': 1}
```

C'est très décevant, tous les mots n'ont qu'une seule occurrence... Le but du stemming est de découper les mots pour ne conserver que la racine. Par exemple, supprimer les `s` en fin de mots.

Les règles de stemming dépendent de la langue et du contexte. Le stemmer le plus connu en anglais est `PorterStemmer`. Ici nous allons utiliser `SnowballStemmer` qui a l'avantage de gérer d'autres langues.  
Effectuons un premier essai avec un `print` de chaque stemming de token :

```python
from nltk.stem import SnowballStemmer
sentence = "He likes apples"

stem_en = SnowballStemmer("english")
for word in nltk.word_tokenize(sentence):
  print(stem_en.stem(word))
# he
# like
# appl
```

Utilisons maintenant une compréhension de liste afin de stocker les résultats dans une liste :

```python
print([stem_en.stem(word) for word in nltk.word_tokenize(sentence)])
# ['he', 'like', 'appl']
```

Nous pouvons maintenant faire un FreqDist sur cette nouvelle liste de tokens, et avec la phrase complète :

```python
sentence = "He likes apples, and you like them too. We have an apple tree!"
sent_stem  = [stem_en.stem(word) for word in nltk.word_tokenize(sentence)]
print(dict(nltk.FreqDist(sent_stem)))
```

Sortie :

```text
{'he': 1, 'like': 2, 'appl': 2, ',': 1, 'and': 1, 'you': 1, 'them': 1, 'too': 1, '.': 1, 'we': 1, 'have': 1, 'an': 1, 'tree': 1, '!': 1}
```

Ce n'est pas très élégant, mais l'information est beaucoup plus pertinente. Les mots comme `appl` et `like` sont bien mis en évidence.

Les règles changent suivant les langues. Par exemple, en anglais, le stemmer retire les suffixes `ed`. En allemand, il est plus utile de retirer `en` et en français `é`. Pense donc à bien sélectionner ton stemmer en fonction de la langue.
{:.alert-info}

## Lemmatizing

Le stemming a un inconvénient : il coupe les suffixes sans comprendre la forme grammaticale. Parfois cela crée des mauvaises surprises. C'est ce qu'on appelle de la force brute.  
Le lemmatizing permet de conserver un `lemma`, qu'on pourrait traduire par racine, qui est plus proche du vrai sens du mot. Par exemple, le lemma de `did` devrait être `do`, celui de `am` devrait être `be`. Il ne suffit donc pas de couper les mots, mais de retrouver son origine. Un lemmatizer s'appuie donc sur le travail de linguistes pour créer les règles. Heureusement pour nous, il existe déjà des lemmatizers bien paramétrés.  
NLTK inclut `WordNetLemmatizer`, mais il n'est disponible que pour l'anglais, et n'est pas le plus efficace. Nous allons ici utiliser la bibliothèque `spacy`, très utilisée en NLP.

```python
import spacy
# Import des règles anglaises
nlp = spacy.load('en_core_web_sm')

sentence = "You are better when I am well."
# spacy découpe automatiquement en tokens avec cette syntaxe :
sent_tokens = nlp(sentence)

for token in sent_tokens:
    print(token, token.lemma_)
```

Sortie :

```text
You you
are be
better well
when when
I I
am be
well well
. .
```

Le résultat semble bon ! Les lemmas semblent de bonne qualité. A noter que nous aurions pu supprimer les pronoms préalablement avec l'étape des stopwords.

**La lemmatization en pratique** : [https://www.youtube.com/watch?v=uoHVztKY6S4](https://www.youtube.com/watch?v=uoHVztKY6S4)  
**Les autres langues supportées par spacy** : [https://spacy.io/usage/models](https://spacy.io/usage/models)
{:.alert-info}

## Quizz

{% capture quiz_data %}
[
  {"question": "Stemmer et lemmatizer :", "options": ["Les objectifs sont identiques : rassembler les mots de même racine, pour leur donner plus de poids dans l'analyse", "Les méthodes sont identiques : tronquer quelques caractères en fin de mot", "Les méthodes sont identiques : tronquer quelques caractères en début de mot"], "correct": 0},
  {"question": "La méthode d'un stemmer est :", "options": ["Force brute : tronquer quelques caractères en fin de mot", "Analyse sémantique et grammaticale"], "correct": 0},
  {"question": "La méthode d'un lemmatizer est :", "options": ["Force brute : tronquer quelques caractères en fin de mot", "Analyse sémantique et grammaticale"], "correct": 1}
]
{% endcapture %}
{% include quiz.html data=quiz_data %}

## Challenge

Tu vas reprendre ton notebook de la ressource précédente, puis effectuer les étapes ci-dessous.

1. A partir de ton texte déjà nettoyé, donc en minuscule, sans stopwords ni ponctuation, utilise un **stemmer** pour rendre le corpus de mots encore plus pertinent, puis utilise FreqDist. Le stemmer a-t-il permis de faire remonter des informations pertinentes en regroupant certains mots de même racine ?
2. A partir de ton texte déjà nettoyé, donc en minuscule, sans stopwords ni ponctuation, utilise un **lemmatizer** pour rendre le corpus de mots encore plus pertinent, puis utilise FreqDist. Le lemmatizer a-t-il permis de faire remonter des informations pertinentes en regroupant certains mots de même racine ?

   Attention, pour cette seconde étape, repars du texte nettoyé, **mais pas du texte après stemmer**. Le but de cet exercice est de comparer les deux méthodes
   {:.alert-warning}

3. Compare les deux méthodes : les mots avec les plus grandes valeurs dans le FreqDist sont-ils les mêmes ?

### Critères de réussite

- NLTK et spacy sont utilisés pour réaliser le preprocessing du texte.
- La comparaison entre stemmer et lemmatizer est effectuée.

---

[Voir la solution](solution){:.alert-info}
