---
title: "NLP 2 - Stemming & Lemmatizing - Solution"
description: "Regroupe les mots de même racine avec deux techniques de preprocessing : le stemming avec NLTK et le lemmatizing avec spaCy."
show_toc: true
parent: "NLP 2 - Stemming & Lemmatizing"
---

Voici une solution au challenge. Ce n'est pas la seule possible, mais elle fonctionne ! Tes résultats dépendront bien sûr du texte que tu as choisi.

Cette solution reprend le notebook de la [solution de la ressource précédente](https://simplonco.github.io/data-nlp-1-intro-to-text-mining-natural-language-processing/solution) : la liste `words_clean` contient les tokens du texte en minuscules, sans stopwords ni ponctuation.

```python
print(len(words_clean))
# 91
print(nltk.FreqDist(words_clean).most_common(8))
# [('laces', 10), ('customers', 4), ('pair', 3), ('shoes', 3), ('elastic', 2), ('many', 2), ('come', 2), ('locks', 2)]
```

## 1. Avec un stemmer

```python
from nltk.stem import SnowballStemmer

stem_en = SnowballStemmer("english")
words_stem = [stem_en.stem(word) for word in words_clean]

freq_stem = nltk.FreqDist(words_stem)
print(freq_stem.most_common(8))
# [('lace', 10), ('custom', 4), ('pair', 3), ('shoe', 3), ('elast', 2), ('mani', 2), ('come', 2), ('comfort', 2)]
```

Le stemmer a regroupé `comfort` et `comfortable` sous la racine `comfort`, qui compte maintenant 2 occurrences. En revanche, il ne rapproche pas `shoelaces` de `laces`, et certaines racines ne sont plus de vrais mots : `custom` pour `customers`, `elast` pour `elastic`, `mani` pour `many`.

## 2. Avec un lemmatizer

On repart bien de `words_clean`, et non de `words_stem`. spaCy travaille sur du texte : on rassemble donc les tokens en une seule chaîne de caractères, avec la méthode `join`.

```python
import spacy
import string

nlp = spacy.load('en_core_web_sm')

words_lemma = []
for token in nlp(" ".join(words_clean)):
  if token.text not in string.punctuation:
    words_lemma.append(token.lemma_)

freq_lemma = nltk.FreqDist(words_lemma)
print(freq_lemma.most_common(8))
# [('lace', 10), ('customer', 4), ('pair', 3), ('shoe', 3), ('tie', 2), ('elastic', 2), ('many', 2), ('come', 2)]
```

spaCy redécoupe le texte avec ses propres règles : `no-tie` devient `no`, `-` et `tie`, et `slip-on` devient `slip`, `-` et `on`. De la ponctuation réapparaît donc après le nettoyage : c'est pourquoi la boucle écarte à nouveau les signes de ponctuation.
{:.alert-warning}

Le lemmatizer donne de vrais mots : `customer`, `elastic`, `many`. Il retrouve aussi des formes que le stemmer ne peut pas deviner en coupant la fin des mots :

```python
for word in ["children", "feet", "older", "learned"]:
  print(word, stem_en.stem(word), nlp(word)[0].lemma_)
```

Sortie :

```text
children children child
feet feet foot
older older old
learned learn learn
```

## 3. Comparaison des deux méthodes

Dans les deux cas, les mots les plus présents sont les mêmes : `lace` (10), `customer` (4, `custom` pour le stemmer), `pair` (3) et `shoe` (3). Sur un texte aussi court, la différence se voit surtout dans le détail :

- le stemmer regroupe `comfort` et `comfortable`, le lemmatizer les garde séparés (un nom et un adjectif) ;
- le lemmatizer fait remonter `good` (2 occurrences, à partir de `best` et `good`), ce que le stemmer ne fait pas ;
- les lemmas restent lisibles, alors que les racines du stemmer sont parfois tronquées.
