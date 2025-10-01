package eval

import "testing"

func TestComputeMetrics(t *testing.T) {
	records := []Record{
		{Actual: "A", Predicted: "A"},
		{Actual: "A", Predicted: "B"},
		{Actual: "B", Predicted: "B"},
		{Actual: "B", Predicted: "B"},
	}

	metrics, err := Compute(records)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if metrics.Total != 4 {
		t.Fatalf("expected total 4, got %d", metrics.Total)
	}

	const epsilon = 1e-9
	if diff := metrics.Accuracy - 0.75; diff > epsilon || diff < -epsilon {
		t.Fatalf("expected accuracy 0.75, got %.6f", metrics.Accuracy)
	}

	if diff := metrics.ManualReviewRate - 0.25; diff > epsilon || diff < -epsilon {
		t.Fatalf("expected manual review rate 0.25, got %.6f", metrics.ManualReviewRate)
	}

	if len(metrics.Intents) != 2 {
		t.Fatalf("expected 2 intents, got %d", len(metrics.Intents))
	}

	intentA := metrics.Intents[0]
	if intentA.Intent != "A" {
		t.Fatalf("expected first intent A, got %s", intentA.Intent)
	}

	if intentA.TP != 1 || intentA.FN != 1 || intentA.FP != 0 {
		t.Fatalf("unexpected counts for intent A: %+v", intentA)
	}

	if diff := intentA.Precision - 1.0; diff > epsilon || diff < -epsilon {
		t.Fatalf("expected precision 1.0, got %.6f", intentA.Precision)
	}

	if diff := intentA.Recall - 0.5; diff > epsilon || diff < -epsilon {
		t.Fatalf("expected recall 0.5, got %.6f", intentA.Recall)
	}

	intentB := metrics.Intents[1]
	if intentB.Intent != "B" {
		t.Fatalf("expected second intent B, got %s", intentB.Intent)
	}

	if intentB.TP != 2 || intentB.FN != 0 || intentB.FP != 1 {
		t.Fatalf("unexpected counts for intent B: %+v", intentB)
	}

	if diff := intentB.Precision - (2.0 / 3.0); diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("expected precision 0.666..., got %.6f", intentB.Precision)
	}

	if diff := intentB.Recall - 1.0; diff > epsilon || diff < -epsilon {
		t.Fatalf("expected recall 1.0, got %.6f", intentB.Recall)
	}
}

func TestComputeMetricsNoRecords(t *testing.T) {
	if _, err := Compute(nil); err == nil {
		t.Fatal("expected error when computing with no records")
	}
}

