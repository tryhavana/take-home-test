package eval

import (
	"errors"
	"sort"
)

// Record holds a single classification instance for evaluation.
type Record struct {
	Actual    string
	Predicted string
}

// IntentMetrics stores precision/recall stats for a specific intent.
type IntentMetrics struct {
	Intent    string
	Support   int
	Precision float64
	Recall    float64
	F1        float64
	TP        int
	FP        int
	FN        int
}

// Metrics aggregates evaluation results for a dataset.
type Metrics struct {
	Total            int
	Accuracy         float64
	ManualReviewRate float64
	Intents          []IntentMetrics
	ConfusionMatrix  map[string]map[string]int
}

// Compute aggregates evaluation metrics for the given records.
func Compute(records []Record) (Metrics, error) {
	if len(records) == 0 {
		return Metrics{}, errors.New("no records provided")
	}

	confusion := make(map[string]map[string]int)
	intentsSet := make(map[string]struct{})

	var correct int
	for _, r := range records {
		if r.Actual == "" || r.Predicted == "" {
			continue
		}

		intentsSet[r.Actual] = struct{}{}
		intentsSet[r.Predicted] = struct{}{}

		if _, exists := confusion[r.Actual]; !exists {
			confusion[r.Actual] = make(map[string]int)
		}
		confusion[r.Actual][r.Predicted]++

		if r.Actual == r.Predicted {
			correct++
		}
	}

	intents := make([]string, 0, len(intentsSet))
	for intent := range intentsSet {
		intents = append(intents, intent)
	}
	sort.Strings(intents)

	intentMetrics := make([]IntentMetrics, 0, len(intents))
	total := len(records)
	var disagreements int

	for _, r := range records {
		if r.Actual != r.Predicted {
			disagreements++
		}
	}

	for _, intent := range intents {
		tp := confusion[intent][intent]

		var fp int
		for actual := range confusion {
			fp += confusion[actual][intent]
		}
		fp -= tp

		var fn int
		for predicted, count := range confusion[intent] {
			if predicted == intent {
				continue
			}
			fn += count
		}

		var precision float64
		if denom := tp + fp; denom > 0 {
			precision = float64(tp) / float64(denom)
		}

		var recall float64
		if denom := tp + fn; denom > 0 {
			recall = float64(tp) / float64(denom)
		}

		var f1 float64
		if precision > 0 && recall > 0 {
			f1 = 2 * precision * recall / (precision + recall)
		}

		support := 0
		for predicted := range confusion[intent] {
			support += confusion[intent][predicted]
		}

		intentMetrics = append(intentMetrics, IntentMetrics{
			Intent:    intent,
			Support:   support,
			Precision: precision,
			Recall:    recall,
			F1:        f1,
			TP:        tp,
			FP:        fp,
			FN:        fn,
		})
	}

	accuracy := float64(correct) / float64(total)
	manualReviewRate := float64(disagreements) / float64(total)

	return Metrics{
		Total:            total,
		Accuracy:         accuracy,
		ManualReviewRate: manualReviewRate,
		Intents:          intentMetrics,
		ConfusionMatrix:  confusion,
	}, nil
}

