with Ada.Command_Line;  use Ada.Command_Line;
with Ada.Float_Text_IO; use Ada.Float_Text_IO;
with Ada.Text_IO;       use Ada.Text_IO;

with Torch;                 use Torch;
with Torch.NN;              use Torch.NN;
with Torch.Optim;           use Torch.Optim;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

procedure Table_Classifier is
   use type C_Float;

   Sample_Count : constant Int64_T := 200;
   Feature_Count : constant Int64_T := 3;

   type Net_Type is new Module with record
      Hidden : Linear := Make_Linear (Feature_Count, 8);
      Output : Linear := Make_Linear (8, 2);
   end record;

   overriding procedure Initialize (N : in out Net_Type);
   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor;

   overriding procedure Initialize (N : in out Net_Type) is
   begin
      Initialize (Module (N));
      N.Register_Module ("Hidden", N.Hidden);
      N.Register_Module ("Output", N.Output);
   end Initialize;

   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor
   is
      Y : Tensor := Relu (Self.Hidden.Forward (X));
   begin
      Y := Self.Output.Forward (Y);
      return Log_Softmax (Y, 1);
   end Forward;

   function Make_Features return Float_Array is
      Result : Float_Array (0 .. Sample_Count * Feature_Count - 1);
   begin
      for Sample in Int64_T range 0 .. Sample_Count - 1 loop
         declare
            Base : constant Int64_T := Sample * Feature_Count;
            Variation : constant C_Float :=
              C_Float (Long_Float (Sample mod 10) / 100.0);
         begin
            if Sample mod 2 = 0 then
               --  Normal machine: cool, little vibration, good pressure.
               Result (Base)     := C_Float (0.20) + Variation;
               Result (Base + 1) := C_Float (0.10) + Variation;
               Result (Base + 2) := C_Float (0.80) - Variation;
            else
               --  Fault: hotter, strong vibration, pressure has fallen.
               Result (Base)     := C_Float (0.80) - Variation;
               Result (Base + 1) := C_Float (0.90) - Variation;
               Result (Base + 2) := C_Float (0.20) + Variation;
            end if;
         end;
      end loop;
      return Result;
   end Make_Features;

   function Make_Labels return Int64_Array is
      Result : Int64_Array (0 .. Sample_Count - 1);
   begin
      for Sample in Result'Range loop
         Result (Sample) := Sample mod 2;
      end loop;
      return Result;
   end Make_Labels;

   Net : Net_Type;
   Features : Tensor :=
     Make_Tensor_From_Float_Array (Make_Features).View
       ((Sample_Count, Feature_Count));
   Labels : Tensor := Make_Tensor_From_Int64_Array (Make_Labels);
   Optimiser : SGD_Type :=
     Make_SGD_Optimiser (Net.Parameters, Make_SGD_Options (0.1));
begin
   Manual_Seed (1);
   for Step in 1 .. 200 loop
      declare
         Scores : Tensor;
         Loss : Tensor;
      begin
         Optimiser.Zero_Grad;
         Scores := Net.Forward (Features);
         Loss := Nll_Loss (Scores, Labels);
         Loss.Backward;
         Optimiser.Step;
         if Step = 1 or else Step mod 25 = 0 then
            Put ("Step" & Step'Image & ", loss: ");
            Put (Loss.Scalar, 1, 6, 0);
            New_Line;
         end if;
      end;
   end loop;

   Net.Eval;
   declare
      Guard : No_Grad_Guard;
      Predicted : Tensor := Net.Forward (Features).Arg_Max (1);
      Correct : Int64_T := Predicted.Eq (Labels).Sum.Scalar;
   begin
      Put_Line ("Correct rows:" & Correct'Image & " /" & Sample_Count'Image);
      Put_Line ("Columns are: temperature, vibration, pressure.");
      Put_Line ("Class 0 means normal; class 1 means a possible fault.");
   end;

   Net.Save
     ((if Argument_Count >= 1 then Argument (1)
       else "table-classifier.pt"));
end Table_Classifier;
