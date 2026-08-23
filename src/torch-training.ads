with Torch.Datasets;
with Torch.NN;

package Torch.Training is

   --  Train and evaluate a classifier whose Forward method returns one row of
   --  log-probabilities per input sample.  The final parameters are saved so
   --  that a separate prediction program can load them later.
   procedure Fit_Classifier
     (Model             : in out Torch.NN.Module'Class;
      Train_Set         : Torch.Datasets.Dataset;
      Test_Set          : Torch.Datasets.Dataset;
      Model_Path        : String;
      Epochs            : Positive := 10;
      Train_Batch_Size  : Int64_T := 64;
      Test_Batch_Size   : Int64_T := 1_000;
      Log_Interval      : Int64_T := 10;
      Learning_Rate     : Long_Float := 0.01;
      Momentum          : Long_Float := 0.5);

end Torch.Training;
