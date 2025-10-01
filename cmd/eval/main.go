package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/tryhavana/take-home-test/pkg/eval"
)

const (
	intentInterested    = "voice_interested"
	intentWantsCallBack = "voice_wants_call_back"
)

func main() {
	datasetPath := flag.String("dataset", "data/dataset.csv", "path to the evaluation dataset CSV")
	flag.Parse()

	if err := run(*datasetPath); err != nil {
		log.Fatalf("evaluation failed: %v", err)
	}
}

func run(datasetPath string) error {
	rows, header, err := loadCSV(datasetPath)
	if err != nil {
		return err
	}

	index, err := buildColumnIndex(header)
	if err != nil {
		return err
	}

	records := make([]eval.Record, 0, len(rows))
	stats := timingStats{}

	for _, row := range rows {
		actual := strings.TrimSpace(row[index["human_generated_intent"]])
		predicted := strings.TrimSpace(row[index["predicted_intent"]])

		if actual == "" || predicted == "" {
			continue
		}

		records = append(records, eval.Record{Actual: actual, Predicted: predicted})

		stats.observe(row, index, actual, predicted)
	}

	metrics, err := eval.Compute(records)
	if err != nil {
		return err
	}

	printSummary(datasetPath, metrics, stats)
	return nil
}

func loadCSV(path string) ([][]string, []string, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("open dataset: %w", err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	reader.FieldsPerRecord = -1

	header, err := reader.Read()
	if err != nil {
		return nil, nil, fmt.Errorf("read header: %w", err)
	}

	rows, err := reader.ReadAll()
	if err != nil {
		return nil, nil, fmt.Errorf("read rows: %w", err)
	}

	return rows, header, nil
}

func buildColumnIndex(header []string) (map[string]int, error) {
	required := []string{
		"human_generated_intent",
		"human_generated_intent_time",
		"predicted_intent",
		"predicted_interested_time",
		"predicted_callback_time",
	}

	index := make(map[string]int, len(header))
	for i, col := range header {
		index[col] = i
	}

	missing := make([]string, 0)
	for _, col := range required {
		if _, ok := index[col]; !ok {
			missing = append(missing, col)
		}
	}

	if len(missing) > 0 {
		sort.Strings(missing)
		return nil, fmt.Errorf("dataset missing required columns: %s", strings.Join(missing, ", "))
	}

	return index, nil
}

type timingStats struct {
	count                     int
	missingPredictedTimestamp int
	humanTimestampParseFail   int
	predTimestampParseFail    int
	sumDiff                   time.Duration
	maxDiff                   time.Duration
}

func (t *timingStats) observe(row []string, index map[string]int, actual, predicted string) {
	if actual != intentInterested && actual != intentWantsCallBack {
		return
	}

	humanTimeStr := strings.TrimSpace(row[index["human_generated_intent_time"]])
	if humanTimeStr == "" {
		return
	}

	humanTime, err := time.Parse(time.RFC3339, humanTimeStr)
	if err != nil {
		t.humanTimestampParseFail++
		return
	}

	predictedTimeStr := pickPredictedTime(row, index, predicted)
	if predictedTimeStr == "" {
		t.missingPredictedTimestamp++
		return
	}

	predTime, err := time.Parse(time.RFC3339, predictedTimeStr)
	if err != nil {
		t.predTimestampParseFail++
		return
	}

	diff := predTime.Sub(humanTime)
	if diff < 0 {
		diff *= -1
	}

	t.count++
	t.sumDiff += diff
	if diff > t.maxDiff {
		t.maxDiff = diff
	}
}

func pickPredictedTime(row []string, index map[string]int, predicted string) string {
	switch predicted {
	case intentInterested:
		return strings.TrimSpace(row[index["predicted_interested_time"]])
	case intentWantsCallBack:
		return strings.TrimSpace(row[index["predicted_callback_time"]])
	default:
		return ""
	}
}

func printSummary(datasetPath string, metrics eval.Metrics, stats timingStats) {
	fmt.Printf("Dataset: %s\n", filepath.Clean(datasetPath))
	fmt.Printf("Total evaluated records: %d\n", metrics.Total)
	fmt.Printf("Accuracy: %.2f%%\n", metrics.Accuracy*100)
	fmt.Printf("Manual review rate: %.2f%%\n", metrics.ManualReviewRate*100)
	fmt.Println()

	fmt.Println("Per-intent metrics:")
	fmt.Printf("%-35s %7s %9s %9s %9s\n", "Intent", "Support", "Precision", "Recall", "F1")
	for _, intentMetric := range metrics.Intents {
		fmt.Printf("%-35s %7d %8.2f%% %8.2f%% %8.2f%%\n",
			intentMetric.Intent,
			intentMetric.Support,
			intentMetric.Precision*100,
			intentMetric.Recall*100,
			intentMetric.F1*100,
		)
	}

	fmt.Println()
	fmt.Println("Confusion matrix (actual -> predicted):")
	printConfusion(metrics.ConfusionMatrix)

	fmt.Println()
	printTimingStats(stats)
}

func printConfusion(confusion map[string]map[string]int) {
	intents := make([]string, 0, len(confusion))
	intentSet := make(map[string]struct{})
	for actual, preds := range confusion {
		intentSet[actual] = struct{}{}
		for predicted := range preds {
			intentSet[predicted] = struct{}{}
		}
	}
	for intent := range intentSet {
		intents = append(intents, intent)
	}
	sort.Strings(intents)

	fmt.Printf("%-35s", "Actual\\Predicted")
	for _, intent := range intents {
		fmt.Printf(" %12s", intent)
	}
	fmt.Println()

	for _, actual := range intents {
		fmt.Printf("%-35s", actual)
		for _, predicted := range intents {
			count := confusion[actual][predicted]
			fmt.Printf(" %12d", count)
		}
		fmt.Println()
	}
}

func printTimingStats(stats timingStats) {
	if stats.count == 0 {
		fmt.Println("Timing accuracy: no comparable timestamps found")
		fmt.Printf("Missing predicted timestamps: %d\n", stats.missingPredictedTimestamp)
		fmt.Printf("Human timestamp parse errors: %d\n", stats.humanTimestampParseFail)
		fmt.Printf("Predicted timestamp parse errors: %d\n", stats.predTimestampParseFail)
		return
	}

	avg := time.Duration(float64(stats.sumDiff) / float64(stats.count))
	fmt.Println("Timing accuracy:")
	fmt.Printf("  Compared records: %d\n", stats.count)
	fmt.Printf("  Average absolute diff: %s\n", formatDuration(avg))
	fmt.Printf("  Max absolute diff: %s\n", formatDuration(stats.maxDiff))
	fmt.Printf("  Missing predicted timestamps: %d\n", stats.missingPredictedTimestamp)
	fmt.Printf("  Human timestamp parse errors: %d\n", stats.humanTimestampParseFail)
	fmt.Printf("  Predicted timestamp parse errors: %d\n", stats.predTimestampParseFail)
}

func formatDuration(d time.Duration) string {
	if d < 0 {
		d = -d
	}

	hours := d / time.Hour
	minutes := (d % time.Hour) / time.Minute
	seconds := (d % time.Minute) / time.Second
	milliseconds := (d % time.Second) / time.Millisecond

	parts := []string{}
	if hours > 0 {
		parts = append(parts, fmt.Sprintf("%dh", hours))
	}
	if minutes > 0 {
		parts = append(parts, fmt.Sprintf("%dm", minutes))
	}
	if seconds > 0 {
		parts = append(parts, fmt.Sprintf("%ds", seconds))
	}
	if milliseconds > 0 && hours == 0 {
		parts = append(parts, fmt.Sprintf("%dms", milliseconds))
	}

	if len(parts) == 0 {
		return "0s"
	}

	return strings.Join(parts, " ")
}

