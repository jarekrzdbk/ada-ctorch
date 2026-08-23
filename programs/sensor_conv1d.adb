with Ada.Command_Line;  use Ada.Command_Line;
with Ada.Float_Text_IO; use Ada.Float_Text_IO;
with Ada.Text_IO;       use Ada.Text_IO;

with Torch;                 use Torch;
with Torch.NN;              use Torch.NN;
with Torch.Optim;           use Torch.Optim;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

procedure Sensor_Conv1d is
   Sample_Count : constant Int64_T := 200;
   Reading_Count : constant Int64_T := 16;

   type Net_Type is new Module with record
      Filters : Conv1d := Make_Conv1d (1, 4, Kernel_Size => 3);
      Output  : Linear := Make_Linear (4 * 14, 2);
   end record;

   overriding procedure Initialize (N : in out Net_Type);
   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor;

   overriding procedure Initialize (N : in out Net_Type) is
   begin
      Initialize (Module (N));
      N.Register_Module ("Filters", N.Filters);
      N.Register_Module ("Output", N.Output);
   end Initialize;

   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor
   is
      Y : Tensor := Relu (Self.Filters.Forward (X));
   begin
      Y := Y.View ((-1, 4 * 14));
      Y := Self.Output.Forward (Y);
      return Log_Softmax (Y, 1);
   end Forward;

   function Make_Readings return Float_Array is
      Result : Float_Array (0 .. Sample_Count * Reading_Count - 1);
   begin
      for Sample in Int64_T range 0 .. Sample_Count - 1 loop
         for Time in Int64_T range 0 .. Reading_Count - 1 loop
            declare
               Index : constant Int64_T := Sample * Reading_Count + Time;
               Offset : constant Long_Float :=
                 Long_Float (Sample mod 7) / 100.0;
            begin
               if Sample mod 2 = 0 then
                  --  Class 0: a slowly rising, smooth signal.
                  Result (Index) := C_Float
                    (Long_Float (Time) / Long_Float (Reading_Count) + Offset);
               else
                  --  Class 1: rapid alternating vibration.
                  Result (Index) := C_Float
                    ((if Time mod 2 = 0 then 0.8 else -0.8) + Offset);
               end if;
            end;
         end loop;
      end loop;
      return Result;
   end Make_Readings;

   function Make_Labels return Int64_Array is
      Result : Int64_Array (0 .. Sample_Count - 1);
   begin
      for Sample in Result'Range loop
         Result (Sample) := Sample mod 2;
      end loop;
      return Result;
   end Make_Labels;

   Net : Net_Type;
   Readings : Tensor :=
     Make_Tensor_From_Float_Array (Make_Readings).View
       ((Sample_Count, 1, Reading_Count));
   Labels : Tensor := Make_Tensor_From_Int64_Array (Make_Labels);
   Optimiser : SGD_Type :=
     Make_SGD_Optimiser (Net.Parameters, Make_SGD_Options (0.05));
begin
   Manual_Seed (1);
   for Step in 1 .. 150 loop
      declare
         Scores : Tensor;
         Loss : Tensor;
      begin
         Optimiser.Zero_Grad;
         Scores := Net.Forward (Readings);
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
      Predicted : Tensor := Net.Forward (Readings).Arg_Max (1);
      Correct : Int64_T := Predicted.Eq (Labels).Sum.Scalar;
   begin
      Put_Line ("Correct sequences:" & Correct'Image & " /" &
                  Sample_Count'Image);
      Put_Line ("Class 0 is smooth; class 1 is rapid vibration.");
   end;

   Net.Save
     ((if Argument_Count >= 1 then Argument (1)
       else "sensor-conv1d.pt"));
end Sensor_Conv1d;
