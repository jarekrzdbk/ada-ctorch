with Ada.Command_Line; use Ada.Command_Line;
with Ada.Text_IO; use Ada.Text_IO;

with Torch; use Torch;
with Torch.Images; use Torch.Images;
with Torch.Models.DCGAN_MNIST;
with Torch.NN; use Torch.NN;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

procedure DCGAN_Generate is
begin
   if Argument_Count < 2 then
      Put_Line
        (Standard_Error,
         "Usage: dcgan_generate GENERATOR.pt OUTPUT.png [COUNT] [SEED]");
      Set_Exit_Status (Failure);
      return;
   end if;

   declare
      Generator_Path : constant String := Argument (1);
      Output_Path : constant String := Argument (2);
      Count : constant Positive :=
        (if Argument_Count >= 3 then Positive'Value (Argument (3)) else 16);
      Seed : constant UInt64_T :=
        (if Argument_Count >= 4 then UInt64_T'Value (Argument (4)) else 1);
   begin
      Manual_Seed (Seed);
      declare
         Generator : Torch.Models.DCGAN_MNIST.Generator_Type;
         Noise : Tensor := Randn
           ((Int64_T (Count), Torch.Models.DCGAN_MNIST.Latent_Size, 1, 1));
         Guard : No_Grad_Guard;
         Images : Tensor;
      begin
         Generator.Load (Generator_Path);
         Generator.Eval;
         Images := Generator.Forward (Noise);
         Save_Grayscale_Grid (Images, Output_Path, Columns => 4);
         Put_Line ("Loaded generator: " & Generator_Path);
         Put_Line ("Generated" & Count'Image & " images.");
         Put_Line ("Saved PNG grid: " & Output_Path);
         Put_Line ("Tensor shape: [" & Images.Size (0)'Image & "," &
                     Images.Size (1)'Image & "," & Images.Size (2)'Image &
                     "," & Images.Size (3)'Image & "]");
      end;
   end;
end DCGAN_Generate;
