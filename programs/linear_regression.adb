with Ada.Command_Line;  use Ada.Command_Line;
with Ada.Float_Text_IO; use Ada.Float_Text_IO;
with Ada.Text_IO;       use Ada.Text_IO;

with Torch;                 use Torch;
with Torch.NN;              use Torch.NN;
with Torch.Optim;           use Torch.Optim;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

procedure Linear_Regression is
   type Net_Type is new Module with record
      Line : Linear := Make_Linear (1, 1);
   end record;

   overriding procedure Initialize (N : in out Net_Type);
   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor;

   overriding procedure Initialize (N : in out Net_Type) is
   begin
      Initialize (Module (N));
      N.Register_Module ("Line", N.Line);
   end Initialize;

   overriding function Forward
     (Self : in out Net_Type; X : Tensor) return Tensor is
     (Self.Line.Forward (X));

   Net : Net_Type;
   X : Tensor := Linspace (-1.0, 1.0, 101).View ((101, 1));
   Desired : Tensor := X * 3.0 + 2.0;
   Optimiser : SGD_Type :=
     Make_SGD_Optimiser (Net.Parameters, Make_SGD_Options (0.1));
begin
   Manual_Seed (1);
   for Step in 1 .. 150 loop
      declare
         Prediction : Tensor := Net.Forward (X);
         Loss : Tensor := Mse_Loss (Prediction, Desired);
      begin
         Optimiser.Zero_Grad;
         Loss.Backward;
         Optimiser.Step;
         if Step = 1 or else Step mod 25 = 0 then
            Put ("Step" & Step'Image & ", mean squared error: ");
            Put (Loss.Scalar, 1, 8, 0);
            New_Line;
         end if;
      end;
   end loop;

   declare
      Guard : No_Grad_Guard;
      Input : Tensor := Make_Tensor_From_Float_Array ((0 => 4.0)).View ((1, 1));
      Prediction : Tensor := Net.Forward (Input);
   begin
      Put ("For x = 4, the trained model predicts y = ");
      Put (Prediction.Scalar, 1, 4, 0);
      Put_Line (" (the exact answer is 14).");
   end;

   Net.Save
     ((if Argument_Count >= 1 then Argument (1)
       else "linear-regression.pt"));
end Linear_Regression;
