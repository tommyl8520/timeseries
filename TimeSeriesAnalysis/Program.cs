using System;
using System.Collections.Generic;
using System.Linq;
using System.Data;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms;
using Microsoft.ML.Transforms.TimeSeries;

public class Program
{
    public class TrafficData
    {
        [LoadColumn(0)]
        public DateTime Date { get; set; }

        [LoadColumn(1)]
        public float Traffic { get; set; }
    }

    public class Prediction
    {
        public float[] PredictedTraffic { get; set; } = Array.Empty<float>();
        public float[] LowerBoundTraffic { get; set; } = Array.Empty<float>();
        public float[] UpperBoundTraffic { get; set; } = Array.Empty<float>();
    }

    static void EvaluateMetrics(IDataView testData, IDataView predictions, MLContext mlContext)
    {
        var actual = mlContext.Data.CreateEnumerable<TrafficData>(testData, true)
            .Select(observed => observed.Traffic).ToList();
        var forecast = mlContext.Data.CreateEnumerable<Prediction>(predictions, true)
            .Select(prediction => prediction.PredictedTraffic[0]).ToList();

        // For a simple evaluation, we compare the 1-step ahead forecast with the actual value.
        // In a real scenario, you'd need to be careful about the alignment.
        var metrics = actual.Zip(forecast, (actualValue, forecastValue) => actualValue - forecastValue).ToList();
        
        if (metrics.Count == 0)
        {
            Console.WriteLine("No metrics to evaluate.");
            return;
        }

        var MAE = metrics.Average(Math.Abs);
        var RMSE = Math.Sqrt(metrics.Average(error => Math.Pow(error, 2)));

        Console.WriteLine("Evaluate Metrics");
        Console.WriteLine("------------------");
        Console.WriteLine($"Mean Absolute Error: {MAE:F3}");
        Console.WriteLine($"Root Mean Squared Error: {RMSE:F3}");
    }

    static void Forecast(MLContext mlContext, IDataView testData, int horizon, TimeSeriesPredictionEngine<TrafficData, Prediction> forecaster)
  {
    Prediction forecast = forecaster.Predict(horizon: horizon);
    var testTrafficData = mlContext.Data.CreateEnumerable<TrafficData>(testData, reuseRowObject: false).ToList();
    for(int i = 0; i < horizon && i < forecast.PredictedTraffic.Length; i++)
    {
      string date = testTrafficData[i].Date.ToShortDateString();
      float actualTraffic = i < testTrafficData.Count ? testTrafficData[i].Traffic : 0;
      float lowerEstimate = Math.Max(0, forecast.LowerBoundTraffic[i]);
      float estimate = forecast.PredictedTraffic[i];
      float upperEstimate = forecast.UpperBoundTraffic[i];
      Console.WriteLine($"Date: {date}\n" + 
                        $"Actual Traffic: {actualTraffic}\n" + 
                        $"Lower Estimate: {lowerEstimate}\n" +
                        $"Forecast: {estimate}\n" +
                        $"Upper Estimate: {upperEstimate}]\n");
    }
  }



    public static void Main(string[] args)
    {
        string dataPath = "../data(1).csv";
        var mlContext = new MLContext();
        
        // Load data
        var dataView = mlContext.Data.LoadFromTextFile<TrafficData>(dataPath, separatorChar: ',', hasHeader: true);
        
        // Handle missing values
        var filledDataView = mlContext.Transforms.ReplaceMissingValues(
            outputColumnName: nameof(TrafficData.Traffic),
            replacementMode: MissingValueReplacingEstimator.ReplacementMode.Mean)
            .Fit(dataView).Transform(dataView);
            
        // Split data (80% train, 20% test) - No shuffling for time series
        var dataCount = mlContext.Data.CreateEnumerable<TrafficData>(filledDataView, false).Count();
        var trainCount = (int)(dataCount * 0.8);
        
        // Use IDataView filtering to split without shuffling
        // A simpler way for this small dataset is to just use TakeRows/SkipRows if available in this version of ML.NET
        // but FilterRowsByRange is more standard if it's there.
        // Actually, we can just use the enumerable to create new DataViews if needed, 
        // but let's stick to simple logic for now.
        
        var allData = mlContext.Data.CreateEnumerable<TrafficData>(filledDataView, false).ToList();
        var trainDataList = allData.Take(trainCount).ToList();
        var testDataList = allData.Skip(trainCount).ToList();
        
        var trainData = mlContext.Data.LoadFromEnumerable(trainDataList);
        var testData = mlContext.Data.LoadFromEnumerable(testDataList);

        // SSA Forecasting Pipeline
        // Adjusted parameters based on the small dataset size (47 points)
        var pipeline = mlContext.Forecasting.ForecastBySsa(
            outputColumnName: nameof(Prediction.PredictedTraffic),
            inputColumnName: nameof(TrafficData.Traffic),
            windowSize: 14,           // Smaller window for small dataset
            seriesLength: 100, // Length of the training series
            trainSize: 80,    // Use all training points
            horizon: 7,               // 1-step ahead for evaluation
            confidenceLevel: 0.95f,
            confidenceLowerBoundColumn: nameof(Prediction.LowerBoundTraffic),
            confidenceUpperBoundColumn: nameof(Prediction.UpperBoundTraffic)
        );

        var model = pipeline.Fit(trainData);
        var predictions = model.Transform(testData);
        var forecastingEngine =  model.CreateTimeSeriesEngine<TrafficData, Prediction>(mlContext);
        Forecast(mlContext, testData, 7, forecastingEngine);
    }
}
