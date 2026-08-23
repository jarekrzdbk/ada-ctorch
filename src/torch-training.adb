with Ada.Float_Text_IO;        use Ada.Float_Text_IO;
with Ada.Long_Float_Text_IO;   use Ada.Long_Float_Text_IO;
with Ada.Strings;              use Ada.Strings;
with Ada.Strings.Fixed;        use Ada.Strings.Fixed;
with Ada.Text_IO;              use Ada.Text_IO;

with Torch.Datasets.Loaders;   use Torch.Datasets.Loaders;
with Torch.Optim;              use Torch.Optim;

package body Torch.Training is

   function Display (I : Int64_T) return String is
     (Trim (I'Image, Side => Both));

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
      Momentum          : Long_Float := 0.5)
   is
      Train_Size : constant UInt64_T := Torch.Datasets.Size (Train_Set);
      Test_Size  : constant UInt64_T := Torch.Datasets.Size (Test_Set);

      Train_Loader : Data_Loader_Type :=
        Make_Data_Loader (Train_Set, Train_Batch_Size, Sequential);
      Test_Loader : Data_Loader_Type :=
        Make_Data_Loader (Test_Set, Test_Batch_Size, Sequential);

      Device : Device_Type := Make_Device (CPU);
      Optimiser : SGD_Type :=
        Make_SGD_Optimiser
          (Model.Parameters,
           Make_SGD_Options (Learning_Rate, Momentum));

      procedure Train_One_Epoch (Epoch : Positive) is
         Batch_Index : Int64_T := 0;
      begin
         Model.Train;
         for Batch of Train_Loader loop
            declare
               Data   : Tensor := Batch.Data;
               Target : Tensor := Batch.Target;
               Output : Tensor;
               Loss   : Tensor;
            begin
               Data := Data.To (Device);
               Target := Target.To (Device);
               Optimiser.Zero_Grad;
               Output := Model.Forward (Data);
               Loss := Nll_Loss (Output, Target);

               if Loss.Is_NaN then
                  raise Program_Error with "loss became NaN";
               end if;

               Loss.Backward;
               Optimiser.Step;

               if Log_Interval > 0
                 and then Batch_Index mod Log_Interval = 0
               then
                  Put (ASCII.CR & "Train Epoch:" & Epoch'Image &
                         ", Batch:" & Batch_Index'Image & ", Data: [" &
                         Display
                           (Int64_T'Min
                              (Int64_T (Train_Size),
                               (Batch_Index + 1) * Batch.Data.Size (0))) &
                         "/" & Display (Int64_T (Train_Size)) &
                         "], Loss: ");
                  Put (Loss.Scalar, 1, 6, 0);
               end if;
            end;
            Batch_Index := Batch_Index + 1;
         end loop;
         New_Line;
      end Train_One_Epoch;

      procedure Test is
         Guard     : No_Grad_Guard;
         Loss_Sum  : Long_Float := 0.0;
         Correct   : Int64_T := 0;
      begin
         Model.Eval;
         for Batch of Test_Loader loop
            declare
               Data      : Tensor := Batch.Data;
               Target    : Tensor := Batch.Target;
               Output    : Tensor;
               Predicted : Tensor;
               Batch_Loss : Float;
            begin
               Data := Data.To (Device);
               Target := Target.To (Device);
               Output := Model.Forward (Data);
               Predicted := Output.Arg_Max (1);
               Batch_Loss := Nll_Loss_Sum (Output, Target);
               Loss_Sum := Loss_Sum + Long_Float (Batch_Loss);
               Correct := Correct + Predicted.Eq (Target).Sum.Scalar;
            end;
         end loop;

         Put ("Test set: Average loss: ");
         Put (Loss_Sum / Long_Float (Test_Size), 1, 4, 0);
         Put (" | Accuracy:" & Correct'Image & " /" & Test_Size'Image & "  ");
         Put (Long_Float (Correct) / Long_Float (Test_Size), 1, 4, 0);
         New_Line;
      end Test;

   begin
      Model.To (Device);
      for Epoch in 1 .. Epochs loop
         Train_One_Epoch (Epoch);
         Test;
      end loop;

      Model.Eval;
      Model.Save (Model_Path);
      Put_Line ("Saved trained model to """ & Model_Path & """.");
   end Fit_Classifier;

end Torch.Training;
