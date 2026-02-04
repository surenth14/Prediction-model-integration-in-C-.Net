using System;
using System.Collections.Generic;
using Microsoft.ML;
using Microsoft.ML.Data;
using System.Diagnostics;

namespace HeightPredictionApp
{
    public class PersonData
    {
        public float Age { get; set; }
        public float Weight { get; set; }
        public float Height { get; set; } // Label
    }

    public class HeightPrediction
    {
        [ColumnName("Score")]
        public float PredictedHeight { get; set; }
    }

    class Program
    {
        static void Main(string[] args)
        {
            // Start measuring the time it takes to train
            var stopwatch = Stopwatch.StartNew();

            // 1. Create ML Context
            var mlContext = new MLContext();

            // 2. Create training data (Age, Weight, Height)
            var trainingData = new List<PersonData>
            {
                new PersonData { Age = 5,  Weight = 20, Height = 105 },
                new PersonData { Age = 10, Weight = 30, Height = 135 },
                new PersonData { Age = 15, Weight = 45, Height = 160 },
                new PersonData { Age = 20, Weight = 65, Height = 170 },
                new PersonData { Age = 25, Weight = 70, Height = 172 },
                new PersonData { Age = 30, Weight = 75, Height = 173 },
                new PersonData { Age = 35, Weight = 78, Height = 172 },
                new PersonData { Age = 40, Weight = 80, Height = 170 },
                new PersonData { Age = 50, Weight = 85, Height = 168 },
                new PersonData { Age = 60, Weight = 80, Height = 165 },
            };

            // 3. Convert to IDataView
            var trainingDataView = mlContext.Data.LoadFromEnumerable(trainingData);

            // 4. Create a pipeline with Linear Regression
            var pipeline = mlContext.Transforms.Concatenate("Features", "Age", "Weight")
                .Append(mlContext.Regression.Trainers.LbfgsPoissonRegression(labelColumnName: "Height", featureColumnName: "Features"));

            Console.WriteLine("Training the model...");

            // 5. Train the model (Linear Regression model is much faster)
            var model = pipeline.Fit(trainingDataView);

            // Stop measuring time and output the training time
            stopwatch.Stop();
            Console.WriteLine($"Training complete. Time taken: {stopwatch.ElapsedMilliseconds} ms");

            // 6. Create prediction engine
            var predictor = mlContext.Model.CreatePredictionEngine<PersonData, HeightPrediction>(model);

            // 7. Ask for user input
            Console.Write("Enter Age: ");
            string ageInput = Console.ReadLine();
            float inputAge = float.Parse(ageInput);

            Console.Write("Enter Weight (kg): ");
            string weightInput = Console.ReadLine();
            float inputWeight = float.Parse(weightInput);

            // 8. Predict
            var input = new PersonData { Age = inputAge, Weight = inputWeight };
            var prediction = predictor.Predict(input);

            // 9. Output result
            Console.WriteLine($"\nDebug: Predicted Height = {prediction.PredictedHeight}");

            if (prediction.PredictedHeight < 50 || prediction.PredictedHeight > 250)
            {
                Console.WriteLine("\n⚠️ Predicted Height is out of realistic range: 0.00 cm");
            }
            else
            {
                Console.WriteLine($"\n✅ Predicted Height: {prediction.PredictedHeight:F2} cm");
            }

            Console.WriteLine("\nPress any key to exit...");
            Console.ReadKey();
        }
    }
}
